"""PCA, Isolation Forest, DeepLog and the unseen-key rule on the same splits as LogBERT.
Thresholds (and DeepLog's g and r) are picked on validation, like LogBERT's.

usage: uv run --group ml scripts/baselines.py HDFS_v1 --split random
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from log_sentinel.adapters.sequences_store import Sequences
from log_sentinel.application.baselines import counts, deeplog_misses, iforest_scores, pca_scores, train_deeplog
from log_sentinel.application.logbert import Vocab
from log_sentinel.domain.detection import prf, tune


def by_threshold(y_val, val, y_test, test):
    best_t, best_f1 = None, -1
    for t in np.unique(np.quantile(val, np.linspace(0.5, 0.9999, 400))):
        f1 = prf(y_val, (val > t).tolist())["f1"]
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return prf(y_test, (test > best_t).tolist())


def main(args):
    data = Sequences(args.dataset)
    parts = {p: data.part(args.split, p) for p in ("train", "val", "test")}
    keys = {p: [data.keys_of(i) for i in idx] for p, idx in parts.items()}
    y = {p: data.labels[idx].tolist() for p, idx in parts.items()}
    vocab = Vocab(k for s in keys["train"] for k in s)
    enc = {p: [vocab.encode(s) for s in seqs] for p, seqs in keys.items()}
    n = len(vocab)
    out = {}

    seen = set(vocab.ids)
    out["unseen_key_rule"] = prf(y["test"], [any(k not in seen for k in s) for s in keys["test"]])

    c = {p: counts(v, n) for p, v in enc.items()}
    val_s, test_s = pca_scores(c["train"], [c["val"], c["test"]])
    out["pca"] = by_threshold(y["val"], val_s, y["test"], test_s)
    val_s, test_s = iforest_scores(c["train"], [c["val"], c["test"]], args.seed)
    out["isolation_forest"] = by_threshold(y["val"], val_s, y["test"], test_s)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train_deeplog(enc["train"], n, device=device, seed=args.seed)
    g_values = list(range(1, 11))
    g, r, _ = tune(y["val"], {g: m.tolist() for g, m in deeplog_misses(model, enc["val"], g_values, device=device).items()},
                   range(args.max_r + 1))
    test_m = deeplog_misses(model, enc["test"], [g], device=device)[g]
    out["deeplog"] = prf(y["test"], (test_m > r).tolist()) | {"g": g, "r": r}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"baselines_{args.dataset}_{args.split}.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, m in out.items():
        print(f"  {name:18} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--split", choices=["random", "chrono"], default="random")
    parser.add_argument("--max-r", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/detection"))
    main(parser.parse_args())
