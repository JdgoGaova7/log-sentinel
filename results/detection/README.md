# Reproducing LogBERT, and testing it the way it would be used

LogBERT (Guo, Yuan & Wu, 2021) is trained on normal log sequences only and flags a sequence when too many of its
masked log keys are not among the model's top-*g* guesses. I rebuilt it from the paper and evaluated it next to the
paper's baselines on the same splits.

```
uv run --group ml scripts/train.py HDFS_v1 --split random     # logbert_<dataset>_<split>.json
uv run --group ml scripts/baselines.py HDFS_v1 --split random # baselines_<dataset>_<split>.json
```

## Setup

| | paper | here |
|---|---|---|
| parser | Drain | Drain (`drain3`), with ids, IPs and numbers masked: HDFS 45 keys (paper 46), BGL 410 (paper 334) |
| HDFS | sessions by block, mean length 19 | 575,061 blocks, 16,838 anomalous, mean length 19.4 |
| BGL | 5-minute sliding windows, mean length 562 | 14,494 non-overlapping 5-minute windows, 1,054 anomalous, mean length 328 |
| training data | ~5,000 normal sequences | 5,000 normal sequences |
| model | 2 layers, 50-dim input, 256-dim hidden | the same: 1.6 M parameters |
| tuned on validation | α, mask ratio, g, r | mask ratio (0.5 to 0.95), g, r; α = 0.1 |

Two splits:

- **random:** shuffle all sequences, train on the first 5,000 normal ones, then 10% validation and 90% test. This is
  the paper's setup.
- **chronological:** train on the *earliest* 5,000 normal sequences and test on what comes after, which is how a
  detector is actually deployed.

## Results (test F1, %)

| | HDFS random | HDFS chrono | BGL random | BGL chrono |
|---|---:|---:|---:|---:|
| **LogBERT, this repo** | **83.2** | 38.1 | 88.1 | 32.6 |
| LogBERT, paper | 82.3 | – | 90.8 | – |
| DeepLog (LSTM), this repo | 81.8 | 64.3 | 85.6 | 36.3 |
| DeepLog, paper | 77.3 | – | 86.1 | – |
| "has a key never seen in training" | 53.2 | **74.2** | **96.8** | 35.3 |
| PCA | 69.9 | 20.4 | 40.3 | 24.3 |
| Isolation Forest | 11.1 | 14.1 | 19.8 | 19.2 |

Precision and recall for every cell are in the JSON files. For LogBERT on the paper's split: HDFS P 88.2 / R 78.7
(paper 87.0 / 78.1), BGL P 86.7 / R 89.6 (paper 89.4 / 92.3).

## What I take from it

- **The reproduction holds.** On the paper's split, LogBERT lands within a point of the paper on HDFS and three points
  on BGL, and beats DeepLog on both, as in the paper.
- **On BGL, a one-line rule beats it.** "Flag the window if it contains a log key never seen in the 5,000 training
  windows" scores 96.8 against LogBERT's 88.1 (and the paper's 90.8). BGL's alerts are mostly messages that never
  appear in normal operation, so novelty alone finds them. The benchmark measures less than it seems to.
- **Tested chronologically, everything collapses.** Train on the past, test on the future, and LogBERT drops from 83 to
  38 on HDFS and from 88 to 33 on BGL. On HDFS the trivial rule (74) and DeepLog (64) hold up better. With a random
  split the test sequences come from the same weeks as the training ones; in production they don't. New normal
  behaviour shows up (new keys, new orders), and a model of "normal" built on an old period calls it anomalous: on
  BGL chrono LogBERT keeps 98% recall but only 20% precision.
- **The model works best when it sees almost nothing.** On HDFS the validation F1 kept rising with the mask ratio,
  up to 90%. With 9 of 10 keys hidden, what's left is mostly "which keys are normal at this position", not the
  sequence context the paper credits for the result.
- **The hypersphere alone isn't a detector.** Thresholding the distance to the centre of normal sequences gives
  F1 52 on HDFS and 28 on BGL, in line with the paper's own ablation (4.6 and 54.2).

## Caveats

- One seed per setting. g was searched up to 30; on BGL the sweep often picked values near that limit (the final
  models use g = 27 and 19), so a wider search might help a little.
- My BGL windows are non-overlapping (the paper's are sliding), so my BGL set is smaller and its sequences shorter.
- Drain's settings differ from the paper's (more keys on BGL), which changes what "a key never seen" means.
