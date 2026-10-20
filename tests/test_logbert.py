import torch

from log_sentinel.application.logbert import (
    DIST,
    MASK,
    PAD,
    UNK,
    LogBERT,
    Vocab,
    batch,
    chunks,
    mask_tokens,
    score,
    token_batches,
)


def test_vocab_maps_unseen_keys_to_unk():
    v = Vocab([10, 11, 10])
    assert v.encode([11, 10, 99]) == [5, 4, UNK]


def test_long_sequences_are_cut_and_batches_respect_the_token_budget():
    assert [len(c) for c in chunks(list(range(1200)))] == [511, 511, 178]
    groups = token_batches([3, 100, 4, 99], max_tokens=210)
    assert sorted(i for g in groups for i in g) == [0, 1, 2, 3]
    assert all(max([3, 100, 4, 99][i] for i in g) + 1 <= 210 // len(g) for g in groups)


def test_masking_never_touches_dist_or_padding_and_masks_at_least_one():
    tokens = batch([[4, 5, 6], [7]], "cpu")
    inputs, masked = mask_tokens(tokens, 0.0, torch.Generator().manual_seed(0))
    assert tokens[0, 0] == DIST and tokens[1, 2] == PAD
    assert masked.sum(1).tolist() == [1, 1] and not masked[:, 0].any()
    assert (inputs[masked] == MASK).all()


def test_score_counts_misses_per_sequence():
    torch.manual_seed(0)
    model = LogBERT(10, embed=8, hidden=16, heads=2)
    misses, distance = score(model, [[4, 5], [6, 7, 8]], torch.zeros(16), [1, 9], mask_ratio=1.0, device="cpu")
    assert misses[9].tolist() == [0, 0]  # every key is in the top 9 of 10 except special ones that can't be targets
    assert (misses[1] <= torch.tensor([2, 3]).numpy()).all() and len(distance) == 2
