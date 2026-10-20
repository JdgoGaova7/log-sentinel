"""Group parsed lines into labelled sequences and split them.

HDFS_v1: one sequence per block, labelled by anomaly_label.csv.
BGL: 5-minute windows, anomalous if any line in it is an alert.
Writes data/sequences/<name>.npz with the line indices of every sequence (keys and raw lines are looked up from
them), labels, start times, and two splits: "random" (as in the paper) and "chrono" (train on the earliest).

usage: uv run scripts/sequences.py HDFS_v1 BGL
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from log_sentinel.adapters.loghub import hdfs_labels
from log_sentinel.domain.sequences import by_session, by_window, split


def main(args):
    for name in args.names:
        parsed = args.parsed / name
        ts = np.load(parsed / "ts.npy")
        if name == "HDFS_v1":
            s = np.load(parsed / "sessions.npz")
            groups = by_session(s["line"].tolist(), s["block"].tolist())
            labels_by_block = hdfs_labels(args.raw / name / "preprocessed" / "anomaly_label.csv")
            names = s["names"]
            ids = sorted(groups)
            seqs = [groups[i] for i in ids]
            labels = [labels_by_block[str(names[i])] for i in ids]
            seq_names = [str(names[i]) for i in ids]
        else:
            alerts = np.load(parsed / "alerts.npy")
            seqs = by_window(ts.tolist(), args.window)
            labels = [int((alerts[w] != "").any()) for w in seqs]
            seq_names = [f"window-{int(ts[w[0]])}" for w in seqs]
        start = np.array([ts[w[0]] for w in seqs])
        offsets = np.cumsum([0] + [len(w) for w in seqs])
        out = {"lines": np.concatenate([np.array(w, dtype=np.int64) for w in seqs]), "offsets": offsets,
               "labels": np.array(labels, dtype=np.int8), "start": start, "names": np.array(seq_names)}
        rng = np.random.default_rng(args.seed)
        orders = {"random": rng.permutation(len(seqs)).tolist(), "chrono": np.argsort(start, kind="stable").tolist()}
        summary = {"sequences": len(seqs), "anomalous": int(sum(labels)),
                   "mean_length": round(float(np.mean([len(w) for w in seqs])), 1)}
        for split_name, order in orders.items():
            shuffle = random.Random(args.seed) if split_name == "random" else None
            train, val, test = split(list(range(len(seqs))), labels, args.train, args.val, order, shuffle)
            for part, idx in (("train", train), ("val", val), ("test", test)):
                out[f"{split_name}_{part}"] = np.array(idx, dtype=np.int64)
            summary[split_name] = {p: {"normal": int(sum(labels[i] == 0 for i in idx)),
                                       "anomalous": int(sum(labels[i] for i in idx))}
                                   for p, idx in (("train", train), ("val", val), ("test", test))}
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / f"{name}.npz", **out)
        print(name, json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--window", type=float, default=300, help="BGL window in seconds (the paper's 5 minutes)")
    parser.add_argument("--train", type=int, default=5000, help="normal sequences to train on (the paper's ~5,000)")
    parser.add_argument("--val", type=float, default=0.1, help="share of the rest used to tune g and r")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--parsed", type=Path, default=Path("data/parsed"))
    parser.add_argument("--out", type=Path, default=Path("data/sequences"))
    main(parser.parse_args())
