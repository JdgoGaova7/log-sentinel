"""Train LogBERT on the normal training sequences, tune g and r on validation, evaluate on test.

usage: uv run --group ml scripts/train.py HDFS_v1 --split random
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from log_sentinel.adapters.sequences_store import Sequences
from log_sentinel.application.logbert import LogBERT, Vocab, score, train
from log_sentinel.domain.detection import prf, tune


def best_threshold(y, values):
    """Distance threshold with the best F1 (for the VHM-only ablation)."""
    best = (None, {"f1": -1})
    for t in np.unique(np.quantile(values, np.linspace(0.5, 0.999, 200))):
        m = prf(y, (values > t).tolist())
        if m["f1"] > best[1]["f1"]:
            best = (float(t), m)
    return best


def main(args):
    data = Sequences(args.dataset)
    parts = {p: data.part(args.split, p) for p in ("train", "val", "test")}
    keys = {p: [data.keys_of(i) for i in idx] for p, idx in parts.items()}
    y = {p: data.labels[idx].tolist() for p, idx in parts.items()}
    vocab = Vocab(k for s in keys["train"] for k in s)
    enc = {p: [vocab.encode(s) for s in seqs] for p, seqs in keys.items()}
    print(f"{args.dataset} {args.split}: {len(vocab) - 4} keys in training; "
          + ", ".join(f"{p} {len(v)}" for p, v in enc.items()), flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_normal = [s for s, label in zip(enc["val"], y["val"]) if label == 0][:2000]
    g_values = list(range(1, args.max_g + 1))
    sweep, best = {}, None
    # the paper tunes the mask ratio on validation too, with the same ratio for training and detection
    for mask in args.masks:
        model = LogBERT(len(vocab)).to(device)
        start = time.time()
        center = train(model, enc["train"], val_normal, mask_ratio=mask, alpha=args.alpha, seed=args.seed,
                       device=device, log=lambda m: None)
        train_seconds = time.time() - start
        val_misses, val_dist = score(model, enc["val"], center, g_values, mask, device, args.seed)
        g, r, val_m = tune(y["val"], {g: m.tolist() for g, m in val_misses.items()}, range(args.max_r + 1))
        sweep[mask] = round(val_m["f1"], 4)
        print(f"  mask {mask}: validation F1 {val_m['f1']:.3f} (g={g}, r={r})", flush=True)
        if best is None or val_m["f1"] > best[4]["f1"]:
            best = (mask, model, center, (g, r), val_m, val_dist, train_seconds)
    args.mask, model, center, (g, r), val_m, val_dist, train_seconds = best
    start = time.time()
    test_misses, test_dist = score(model, enc["test"], center, [g], args.mask, device, args.seed)
    score_seconds = time.time() - start
    test_m = prf(y["test"], (test_misses[g] > r).tolist())
    t, _ = best_threshold(y["val"], val_dist)
    vhm_only = prf(y["test"], (test_dist > t).tolist())

    out = {"dataset": args.dataset, "split": args.split, "g": g, "r": r, "mask_ratio": args.mask, "alpha": args.alpha,
           "validation_f1_by_mask": sweep,
           "train_keys": len(vocab) - 4, "train_sequences": len(enc["train"]),
           "val": val_m, "test": test_m, "test_distance_only": vhm_only,
           "train_seconds": round(train_seconds, 1), "test_sequences_per_second": round(len(enc["test"]) / score_seconds),
           "parameters": sum(p.numel() for p in model.parameters())}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"logbert_{args.dataset}_{args.split}.json").write_text(json.dumps(out, indent=1) + "\n")
    args.models.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "center": center, "vocab": vocab.ids, "g": g, "r": r,
                "mask_ratio": args.mask}, args.models / f"logbert_{args.dataset}_{args.split}.pt")
    print(json.dumps({k: out[k] for k in ("g", "r", "test", "test_distance_only")}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--split", choices=["random", "chrono"], default="random")
    parser.add_argument("--masks", type=float, nargs="+", default=[0.5, 0.65, 0.8, 0.9, 0.95])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--max-g", type=int, default=30)
    parser.add_argument("--max-r", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/detection"))
    parser.add_argument("--models", type=Path, default=Path("data/models"))
    main(parser.parse_args())
