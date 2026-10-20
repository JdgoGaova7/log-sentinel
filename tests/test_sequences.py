from log_sentinel.domain.sequences import by_session, by_window, split


def test_sessions_keep_line_order():
    assert by_session([0, 1, 2, 3], [7, 8, 7, 7]) == {7: [0, 2, 3], 8: [1]}


def test_windows_are_aligned_and_skip_silence():
    ts = [0, 10, 299, 300, 1000, 1001]
    assert by_window(ts, 300) == [[0, 1, 2], [3], [4, 5]]


def test_split_trains_on_normal_only_and_keeps_order():
    labels = [0, 1, 0, 0, 1, 0]
    train, val, test = split(list(range(6)), labels, n_train=2, val_fraction=0.5, order=[5, 4, 3, 2, 1, 0])
    assert train == [5, 3]
    assert val == [4, 2] and test == [1, 0]


def test_random_split_spreads_early_anomalies_over_val_and_test():
    import random
    labels = [1] * 50 + [0] * 1000
    _, val, test = split(list(range(1050)), labels, n_train=500, val_fraction=0.5, order=list(range(1050)),
                         rng=random.Random(0))
    assert 10 < sum(labels[i] for i in val) < 40
