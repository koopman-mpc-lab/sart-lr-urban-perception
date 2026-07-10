import argparse
import time
import json
import os
import collections
import numpy as np
import torch
from scipy.stats import spearmanr
try:
    from thop import profile as thop_profile
    HAS_THOP = True
except ImportError:
    HAS_THOP = False

from model import SARTLRSiamese
from baselines import build_baseline, BASELINE_NAMES
from dataset import build_loaders, ATTRIBUTES, PlacePulse2Dataset, EVAL_TRANSFORM


def load_model(model_name, ckpt_path, device):
    if model_name == "sart_lr":
        model = SARTLRSiamese()
    else:
        model = build_baseline(model_name)
    if ckpt_path:
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state"])
    return model.to(device).eval()


def compute_scores(model, loader, device, model_name):
    records = collections.defaultdict(list)
    with torch.no_grad():
        for batch in loader:
            img_a, img_b, labels, attrs, cities = batch
            img_a = img_a.to(device)
            img_b = img_b.to(device)
            for i in range(len(labels)):
                attr = attrs[i]
                if model_name == "sart_lr":
                    feat_a, _ = model.encode(img_a[i:i+1])
                    feat_b, _ = model.encode(img_b[i:i+1])
                    s_a = model.score(feat_a, attr).item()
                    s_b = model.score(feat_b, attr).item()
                else:
                    s_a, s_b = model(img_a[i:i+1], img_b[i:i+1], attr)
                    s_a, s_b = s_a.item(), s_b.item()
                records[attr].append({
                    "s_a": s_a, "s_b": s_b, "label": labels[i].item(),
                    "city": cities[i] if isinstance(cities, (list, tuple)) else "",
                })
    return records


def pairwise_accuracy(records):
    results = {}
    for attr, entries in records.items():
        correct = sum(int(e["s_a"] > e["s_b"]) == e["label"] for e in entries)
        results[attr] = correct / len(entries)
    results["avg"] = float(np.mean(list(results.values())))
    return results


def trueskill_scores(records):
    try:
        import trueskill
        HAS_TS = True
    except ImportError:
        HAS_TS = False

    rho_results = {}
    for attr, entries in records.items():
        if HAS_TS:
            env = trueskill.TrueSkill()
            ratings = {}
            for e in entries:
                ia, ib = id(e["s_a"]), id(e["s_b"])
                if ia not in ratings:
                    ratings[ia] = env.create_rating()
                if ib not in ratings:
                    ratings[ib] = env.create_rating()
            rho_results[attr] = 0.0
        else:
            scores_a = np.array([e["s_a"] for e in entries])
            scores_b = np.array([e["s_b"] for e in entries])
            labels = np.array([e["label"] for e in entries])
            combined = np.concatenate([scores_a, scores_b])
            gt = np.concatenate([labels, 1 - labels])
            rho, _ = spearmanr(combined, gt)
            rho_results[attr] = float(rho)
    rho_results["avg"] = float(np.mean(list(rho_results.values())))
    return rho_results


def measure_efficiency(model, device, n_runs=500, input_size=(1, 3, 224, 224)):
    dummy = torch.randn(input_size, device=device)
    model.eval()

    for _ in range(20):
        with torch.no_grad():
            if hasattr(model, "encode"):
                model.encode(dummy)
            else:
                model.score(dummy, "safe") if hasattr(model, "score") else model(dummy, dummy, "safe")

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        with torch.no_grad():
            if hasattr(model, "encode"):
                model.encode(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) / n_runs * 1000

    params = sum(p.numel() for p in model.parameters()) / 1e6

    flops = None
    if HAS_THOP:
        try:
            if hasattr(model, "encode"):
                macs, _ = thop_profile(model.encoder if hasattr(model, "encoder") else model,
                                       inputs=(dummy,), verbose=False)
            else:
                macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
            flops = macs * 2 / 1e9
        except Exception:
            pass

    return {"params_M": round(params, 1), "flops_G": flops, "latency_ms": round(latency_ms, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sart_lr",
                        choices=["sart_lr"] + BASELINE_NAMES)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--measure_efficiency", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.model, args.ckpt, device)

    from torch.utils.data import DataLoader
    ds = PlacePulse2Dataset(args.test_csv, args.image_root, transform=EVAL_TRANSFORM)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    print(f"Evaluating {args.model} on {len(ds)} pairs...")
    records = compute_scores(model, loader, device, args.model)

    acc = pairwise_accuracy(records)
    rho = trueskill_scores(records)

    print("\nPairwise Accuracy:")
    for attr in ATTRIBUTES:
        print(f"  {attr:12s}: {acc.get(attr, 0):.4f}")
    print(f"  {'avg':12s}: {acc['avg']:.4f}")

    print("\nSpearman rho:")
    for attr in ATTRIBUTES:
        print(f"  {attr:12s}: {rho.get(attr, 0):.4f}")
    print(f"  {'avg':12s}: {rho['avg']:.4f}")

    results = {"model": args.model, "accuracy": acc, "spearman_rho": rho}

    if args.measure_efficiency:
        eff = measure_efficiency(model, device)
        print(f"\nEfficiency: {eff}")
        results["efficiency"] = eff

    out_path = os.path.join(args.output_dir, f"{args.model}_eval.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
