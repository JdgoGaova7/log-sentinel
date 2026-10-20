"""Specialist vs. generalist: LogBERT and a local LLM on the same balanced sample of test sequences.

usage: uv run --group ml scripts/evaluate_llm.py HDFS_v1 --model qwen3:4b-instruct --shots 0
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from log_sentinel.adapters.loghub import read_lines, strip_bgl_label
from log_sentinel.adapters.ollama import OllamaLLM
from log_sentinel.adapters.sequences_store import Sequences
from log_sentinel.application.llm_detector import ask, precision_at_prevalence, render
from log_sentinel.application.logbert import LogBERT, Vocab, score
from log_sentinel.domain.detection import prf

SYSTEMS = {"HDFS_v1": ("HDFS (Hadoop distributed file system)", "one data block's lifetime", "block", False),
           "BGL": ("the BlueGene/L supercomputer", "a 5-minute window", "window", True)}
FILES = {"HDFS_v1": "HDFS_v1/HDFS.log", "BGL": "BGL/BGL.log"}


def sample(data, part, n, rng):
    idx = data.part("random", part)
    y = data.labels[idx]
    return np.concatenate([rng.choice(idx[y == 0], n, replace=False), rng.choice(idx[y == 1], n, replace=False)])


def summarize(y, pred, prevalence):
    m = prf(y, pred)
    negatives = sum(1 for t in y if t == 0)
    fpr = m["fp"] / negatives
    return m | {"false_positive_rate": fpr, "precision_at_real_prevalence": precision_at_prevalence(m["recall"], fpr, prevalence)}


def main(args):
    data = Sequences(args.dataset)
    rng = np.random.default_rng(args.seed)
    chosen = sample(data, "test", args.n, rng)
    shots_idx = sample(data, "val", args.shots, rng) if args.shots else []
    every = [i for s in list(chosen) + list(shots_idx) for i in data.line_indices(s)]
    raw = read_lines(args.raw / FILES[args.dataset], every)
    clean = strip_bgl_label if args.dataset == "BGL" else (lambda line: line)
    system, what, unit, dedupe = SYSTEMS[args.dataset]
    text = lambda s: render([clean(raw[i]) for i in data.line_indices(s)], dedupe)
    examples = [("anomalous" if data.labels[s] else "normal", text(s)) for s in shots_idx]
    y = data.labels[chosen].tolist()
    prevalence = float(data.labels[data.part("random", "test")].mean())

    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_{args.model.replace(':', '_')}_{args.shots}shot"
    log = args.out / f"answers_{tag}.jsonl"
    done = {r["seq"]: r for r in map(json.loads, log.open())} if log.exists() else {}
    llm = OllamaLLM(args.model, num_ctx=args.num_ctx)

    def run(s):
        start = time.time()
        reply = ask(llm, text(s), system, what, unit, examples)
        return {"seq": int(s), "label": int(data.labels[s]), "seconds": round(time.time() - start, 2), **reply}

    todo = [s for s in chosen if int(s) not in done]
    with log.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(run, todo):
            done[row["seq"]] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
    answers = [done[int(s)] for s in chosen]
    llm_result = summarize(y, [a["anomalous"] for a in answers], prevalence) | {
        "median_seconds": float(np.median([a["seconds"] for a in answers]))}

    ckpt = torch.load(args.models / f"logbert_{args.dataset}_random.pt", weights_only=False)
    vocab = Vocab([])
    vocab.ids = ckpt["vocab"]
    model = LogBERT(len(vocab)).to("cuda")
    model.load_state_dict(ckpt["state"])
    seqs = [vocab.encode(data.keys_of(s)) for s in chosen]
    start = time.time()
    misses, _ = score(model, seqs, ckpt["center"], [ckpt["g"]], ckpt["mask_ratio"], "cuda", args.seed)
    seconds = (time.time() - start) / len(seqs)
    logbert_result = summarize(y, (misses[ckpt["g"]] > ckpt["r"]).tolist(), prevalence) | {"median_seconds": seconds}

    out = {"dataset": args.dataset, "model": args.model, "shots": args.shots, "sample": f"{args.n} normal + {args.n} anomalous",
           "real_prevalence": prevalence, "llm": llm_result, "logbert": logbert_result}
    (args.out / f"summary_{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    for name in ("llm", "logbert"):
        r = out[name]
        print(f"  {name:8} P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} "
              f"FPR {r['false_positive_rate']:.3f} precision@{prevalence:.1%} {r['precision_at_real_prevalence']:.3f} "
              f"{r['median_seconds']:.4f} s/seq")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=list(SYSTEMS))
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--shots", type=int, default=0, help="labelled examples of each class in the prompt")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--num-ctx", type=int, default=15360)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--models", type=Path, default=Path("data/models"))
    parser.add_argument("--out", type=Path, default=Path("results/llm"))
    main(parser.parse_args())
