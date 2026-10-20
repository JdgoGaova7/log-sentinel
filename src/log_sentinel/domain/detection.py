"""LogBERT's decision rule and the metrics, in plain Python."""


def is_anomalous(misses: int, r: int) -> bool:
    """A sequence is anomalous when more than r of its masked keys were not among the top-g predictions."""
    return misses > r


def prf(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def tune(y_true: list[int], misses_by_g: dict[int, list[int]], r_values) -> tuple[int, int, dict]:
    """The (g, r) with the best F1 on validation, as the paper does."""
    best = None
    for g, misses in misses_by_g.items():
        for r in r_values:
            m = prf(y_true, [is_anomalous(x, r) for x in misses])
            if best is None or m["f1"] > best[2]["f1"]:
                best = (g, r, m)
    return best
