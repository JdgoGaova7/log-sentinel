"""A small set for the console: HDFS sessions and BGL windows from the test set with LogBERT's verdict and, per line,
how surprised the model was (rank of the real key when masked alone), plus SSH incidents for triage.

usage: uv run --group ml scripts/demo_data.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from log_sentinel.adapters.loghub import read_lines, strip_bgl_label
from log_sentinel.adapters.sequences_store import Sequences
from log_sentinel.application.logbert import LogBERT, Vocab, explain, score

FILES = {"HDFS_v1": "HDFS_v1/HDFS.log", "BGL": "BGL/BGL.log"}
SYSTEMS = {"HDFS_v1": "HDFS (Hadoop distributed file system)", "BGL": "the BlueGene/L supercomputer"}


def main(args):
    rng = np.random.default_rng(args.seed)
    out = []
    for name, n in (("HDFS_v1", args.hdfs), ("BGL", args.bgl)):
        data = Sequences(name)
        test = data.part("random", "test")
        y = data.labels[test]
        chosen = np.concatenate([rng.choice(test[y == 1], n // 2, replace=False), rng.choice(test[y == 0], n // 2, replace=False)])
        ckpt = torch.load(args.models / f"logbert_{name}_random.pt", weights_only=False)
        vocab = Vocab([])
        vocab.ids = ckpt["vocab"]
        reverse = {v: k for k, v in vocab.ids.items()}
        templates = json.loads((Path("data/parsed") / name / "templates.json").read_text())
        model = LogBERT(len(vocab)).to("cuda")
        model.load_state_dict(ckpt["state"])
        seqs = [vocab.encode(data.keys_of(s)) for s in chosen]
        misses, _ = score(model, seqs, ckpt["center"], [ckpt["g"]], ckpt["mask_ratio"], "cuda", args.seed)
        raw = read_lines(args.raw / FILES[name], [i for s in chosen for i in data.line_indices(s)])
        for s, seq, miss in zip(chosen, seqs, misses[ckpt["g"]]):
            lines = data.line_indices(s)[: args.max_lines]
            ranks, guesses = explain(model, seq[: args.max_lines])
            clean = strip_bgl_label if name == "BGL" else (lambda x: x)
            out.append({
                "id": f"{name}-{int(s)}", "dataset": name, "system": SYSTEMS[name], "name": str(data.data["names"][s]),
                "label": int(data.labels[s]), "flagged": bool(miss > ckpt["r"]), "misses": int(miss), "r": ckpt["r"],
                "start": float(data.data["start"][s]), "length": int(len(data.line_indices(s))),
                "lines": [{"text": clean(raw[i]), "rank": rk, "unseen": k == 3,
                           "expected": [templates.get(str(reverse.get(gid, "")), "?") for gid in gs]}
                          for i, rk, gs, k in zip(lines, ranks, guesses, seq)],
            })
    triage = json.loads((args.triage / "incidents.json").read_text()) if (args.triage / "incidents.json").exists() else []
    for inc in triage:
        if inc["id"].startswith("ssh"):
            out.append({"id": inc["id"], "dataset": "SSH", "system": inc["system"], "name": inc["id"],
                        "label": int(inc["truth_verdict"] == "security incident"), "flagged": None, "misses": None,
                        "lines": [{"text": t, "rank": None, "unseen": False, "expected": []} for t in inc["lines"]]})
    args.out.write_text(json.dumps(out))
    print(f"{len(out)} sequences in {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdfs", type=int, default=60)
    parser.add_argument("--bgl", type=int, default=40)
    parser.add_argument("--max-lines", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--models", type=Path, default=Path("data/models"))
    parser.add_argument("--triage", type=Path, default=Path("results/triage"))
    parser.add_argument("--out", type=Path, default=Path("data/demo.json"))
    main(parser.parse_args())
