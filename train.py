import argparse
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from model import SARTLRSiamese
from baselines import build_baseline, BASELINE_NAMES
from dataset import build_loaders, ATTRIBUTES


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pairwise_accuracy(model, loader, device, dtype):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            img_a, img_b, labels, attrs, _ = batch
            img_a = img_a.to(device, dtype=dtype)
            img_b = img_b.to(device, dtype=dtype)
            labels = labels.to(device)
            for i, attr in enumerate(attrs):
                if hasattr(model, "heads"):
                    if isinstance(model, SARTLRSiamese):
                        feat_a, _ = model.encode(img_a[i:i+1])
                        feat_b, _ = model.encode(img_b[i:i+1])
                        s_a = model.score(feat_a, attr)
                        s_b = model.score(feat_b, attr)
                    else:
                        s_a, s_b = model(img_a[i:i+1], img_b[i:i+1], attr)
                    pred = int(s_a.item() > s_b.item())
                else:
                    s_a, s_b = model(img_a[i:i+1], img_b[i:i+1])
                    pred = int(s_a.item() > s_b.item())
                correct += int(pred == labels[i].item())
                total += 1
    return correct / total if total > 0 else 0.0


def train_one_epoch(model, loader, optimizer, scaler, device, dtype, is_sartlr):
    model.train()
    total_loss = 0.0
    n = 0
    for batch in loader:
        img_a, img_b, labels, attrs, _ = batch
        img_a = img_a.to(device, dtype=dtype)
        img_b = img_b.to(device, dtype=dtype)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with autocast(dtype=torch.bfloat16):
            if is_sartlr:
                attr_losses = []
                for attr in ATTRIBUTES:
                    mask = [a == attr for a in attrs]
                    if not any(mask):
                        continue
                    idx = torch.tensor([i for i, m in enumerate(mask) if m], device=device)
                    loss, *_ = model.compute_loss(
                        img_a[idx], img_b[idx], labels[idx], attr
                    )
                    attr_losses.append(loss)
                if not attr_losses:
                    continue
                loss = torch.stack(attr_losses).mean()
            else:
                attr_losses = []
                for attr in ATTRIBUTES:
                    mask = [a == attr for a in attrs]
                    if not any(mask):
                        continue
                    idx = torch.tensor([i for i, m in enumerate(mask) if m], device=device)
                    loss = model.compute_loss(img_a[idx], img_b[idx], labels[idx], attr)
                    attr_losses.append(loss)
                if not attr_losses:
                    continue
                loss = torch.stack(attr_losses).mean()

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


def build_model(model_name, args):
    if model_name == "sart_lr":
        return SARTLRSiamese(
            lambda_s=args.lambda_s,
            lambda_r=args.lambda_r,
        )
    return build_baseline(model_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sart_lr",
                        choices=["sart_lr"] + BASELINE_NAMES)
    parser.add_argument("--split_dir", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--output_dir", default="checkpoints")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--max_epochs", type=int, default=60)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lambda_s", type=float, default=0.05)
    parser.add_argument("--lambda_r", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    loaders = build_loaders(args.split_dir, args.image_root,
                            args.batch_size, args.num_workers)

    model = build_model(args.model, args)
    model = model.to(device)
    is_sartlr = args.model == "sart_lr"

    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    warmup_sched = LinearLR(optimizer, start_factor=1e-6, end_factor=1.0,
                            total_iters=args.warmup_epochs)
    cosine_sched = CosineAnnealingLR(optimizer,
                                     T_max=args.max_epochs - args.warmup_epochs,
                                     eta_min=1e-6)
    scheduler = SequentialLR(optimizer, [warmup_sched, cosine_sched],
                             milestones=[args.warmup_epochs])
    scaler = GradScaler()

    best_val_loss = float("inf")
    no_improve = 0
    history = []

    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer,
                                     scaler, device, dtype, is_sartlr)
        scheduler.step()

        val_loss = 0.0
        if "val" in loaders:
            model.eval()
            n = 0
            with torch.no_grad():
                for batch in loaders["val"]:
                    img_a, img_b, labels, attrs, _ = batch
                    img_a = img_a.to(device, dtype=dtype)
                    img_b = img_b.to(device, dtype=dtype)
                    labels = labels.to(device)
                    with autocast(dtype=torch.bfloat16):
                        if is_sartlr:
                            attr_losses = []
                            for attr in ATTRIBUTES:
                                mask = [a == attr for a in attrs]
                                if not any(mask):
                                    continue
                                idx = torch.tensor(
                                    [i for i, m in enumerate(mask) if m], device=device)
                                loss, *_ = model.compute_loss(
                                    img_a[idx], img_b[idx], labels[idx], attr)
                                attr_losses.append(loss)
                            if attr_losses:
                                val_loss += torch.stack(attr_losses).mean().item()
                                n += 1
                        else:
                            attr_losses = []
                            for attr in ATTRIBUTES:
                                mask = [a == attr for a in attrs]
                                if not any(mask):
                                    continue
                                idx = torch.tensor(
                                    [i for i, m in enumerate(mask) if m], device=device)
                                loss = model.compute_loss(
                                    img_a[idx], img_b[idx], labels[idx], attr)
                                attr_losses.append(loss)
                            if attr_losses:
                                val_loss += torch.stack(attr_losses).mean().item()
                                n += 1
            val_loss = val_loss / max(n, 1)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d} | train={train_loss:.4f} | val={val_loss:.4f} | {elapsed:.1f}s")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            ckpt = os.path.join(args.output_dir, f"{args.model}_best.pt")
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_loss": val_loss, "args": vars(args)}, ckpt)
            print(f"  -> saved best checkpoint (val_loss={val_loss:.4f})")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
                break

    import json
    with open(os.path.join(args.output_dir, f"{args.model}_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print("Training complete.")


if __name__ == "__main__":
    main()
