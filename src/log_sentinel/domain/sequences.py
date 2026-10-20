"""From one key per log line to sequences: HDFS by block (session), BGL by time window."""
from collections import defaultdict


def by_session(lines: list[int], sessions: list[int]) -> dict[int, list[int]]:
    """session -> its line indices, in file (= time) order."""
    out = defaultdict(list)
    for line, session in zip(lines, sessions):
        out[session].append(line)
    return dict(out)


def by_window(timestamps: list[float], seconds: float) -> list[list[int]]:
    """Consecutive, non-overlapping windows of `seconds`; empty windows are skipped."""
    windows, current, start = [], [], None
    for i, t in enumerate(timestamps):
        if start is None or t >= start + seconds:
            if current:
                windows.append(current)
            # windows are aligned to multiples of `seconds`, so a quiet hour doesn't shift the next ones
            start, current = t - t % seconds, []
        current.append(i)
    if current:
        windows.append(current)
    return windows


def split(indices: list[int], labels: list[int], n_train: int, val_fraction: float, order: list[int], rng=None):
    """Train: the first n_train normal sequences in `order`; the rest, val then test.

    `order` is shuffled for the paper's random split, or chronological to ask the harder question:
    does a model trained on the past catch what comes later? With a random order pass `rng`: the anomalies met
    while filling the training set would otherwise all land at the front of the rest, in validation.
    """
    ranked = [indices[i] for i in order]
    train, rest = [], []
    for i in ranked:
        (train if labels[i] == 0 and len(train) < n_train else rest).append(i)
    if rng is not None:
        rng.shuffle(rest)
    n_val = int(len(rest) * val_fraction)
    return train, rest[:n_val], rest[n_val:]
