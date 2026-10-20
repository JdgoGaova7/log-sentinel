from log_sentinel.domain.detection import is_anomalous, prf, tune


def test_more_than_r_misses():
    assert not is_anomalous(2, r=2) and is_anomalous(3, r=2)


def test_prf():
    m = prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["precision"], m["recall"], m["f1"]) == (0.5, 0.5, 0.5)


def test_tune_picks_best_g_and_r():
    y = [1, 1, 0, 0]
    g, r, m = tune(y, {1: [5, 2, 3, 3], 5: [3, 2, 0, 0]}, range(4))
    assert (g, r, m["f1"]) == (5, 0, 1.0)
