import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


ATTRIBUTES = ["safe", "lively", "beautiful", "wealthy", "depressing", "boring"]

CROSS_CITY_HELD_OUT = {
    "Boston", "New York", "Mexico City", "Sao Paulo", "Santiago",
    "London", "Paris", "Barcelona", "Berlin", "Moscow",
    "Tokyo", "Bangkok", "Singapore", "Sydney", "Johannesburg", "Cape Town",
}

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class PlacePulse2Dataset(Dataset):
    """
    Expects a CSV with columns:
      city, attribute, image_path_a, image_path_b, label (0 or 1)
    label = 1 means image_a was judged higher on the attribute.
    """
    def __init__(self, csv_path, image_root, transform=None, attributes=None):
        self.df = pd.read_csv(csv_path)
        self.image_root = image_root
        self.transform = transform or EVAL_TRANSFORM
        if attributes is not None:
            self.df = self.df[self.df["attribute"].isin(attributes)].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def _load(self, rel_path):
        path = os.path.join(self.image_root, rel_path)
        img = Image.open(path).convert("RGB")
        return self.transform(img)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_a = self._load(row["image_path_a"])
        img_b = self._load(row["image_path_b"])
        label = int(row["label"])
        attribute = row["attribute"]
        city = row.get("city", "")
        return img_a, img_b, label, attribute, city


def random_split_csv(csv_path, out_dir, seed=42,
                     train_ratio=0.8, val_ratio=0.1):
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for attr, grp in df.groupby("attribute"):
        idx = rng.permutation(len(grp))
        n_train = int(len(grp) * train_ratio)
        n_val = int(len(grp) * val_ratio)
        splits["train"].append(grp.iloc[idx[:n_train]])
        splits["val"].append(grp.iloc[idx[n_train:n_train + n_val]])
        splits["test"].append(grp.iloc[idx[n_train + n_val:]])
    for name, frames in splits.items():
        pd.concat(frames).reset_index(drop=True).to_csv(
            os.path.join(out_dir, f"{name}.csv"), index=False
        )


def cross_city_split_csv(csv_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    held_out_mask = df["city"].isin(CROSS_CITY_HELD_OUT)
    df[~held_out_mask].reset_index(drop=True).to_csv(
        os.path.join(out_dir, "train_40cities.csv"), index=False
    )
    df[held_out_mask].reset_index(drop=True).to_csv(
        os.path.join(out_dir, "test_16cities.csv"), index=False
    )


def build_loaders(split_dir, image_root, batch_size=256, num_workers=8):
    loaders = {}
    for split in ("train", "val", "test"):
        csv = os.path.join(split_dir, f"{split}.csv")
        if not os.path.exists(csv):
            continue
        tf = TRAIN_TRANSFORM if split == "train" else EVAL_TRANSFORM
        ds = PlacePulse2Dataset(csv, image_root, transform=tf)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )
    return loaders
