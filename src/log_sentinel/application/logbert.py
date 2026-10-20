"""LogBERT (Guo, Yuan & Wu, 2021): a small Transformer encoder trained only on normal log sequences.

Task I, MLKP: predict randomly masked log keys. Task II, VHM: pull the sequence representation (the DIST token)
towards the centre of the normal ones. At test time, a masked key that isn't among the g most likely predictions is a
"miss"; a sequence with more than r misses is anomalous.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PAD, MASK, DIST, UNK = 0, 1, 2, 3
SPECIAL = 4
MAX_LEN = 512


class Vocab:
    """Log keys seen in training get an id; anything new at test time is UNK, which always counts as a miss."""

    def __init__(self, keys):
        self.ids = {k: i + SPECIAL for i, k in enumerate(sorted(set(keys)))}

    def __len__(self):
        return len(self.ids) + SPECIAL

    def encode(self, keys):
        return [self.ids.get(k, UNK) for k in keys]


def chunks(seq, size=MAX_LEN - 1):
    """Long BGL windows are cut into pieces the model can read; their misses are added up."""
    return [seq[i:i + size] for i in range(0, len(seq), size)] or [[]]


def sinusoid(length, dim):
    pos = torch.arange(length).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe


class LogBERT(nn.Module):
    # the paper: 2 layers, 50-dimensional input representation, 256-dimensional hidden vectors
    def __init__(self, vocab_size, embed=50, hidden=256, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.key = nn.Embedding(vocab_size, embed, padding_idx=PAD)
        self.register_buffer("position", sinusoid(MAX_LEN, embed))
        self.project = nn.Linear(embed, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, tokens):
        x = self.project(self.key(tokens) + self.position[: tokens.shape[1]])
        h = self.encoder(x, src_key_padding_mask=tokens == PAD)
        return self.out(h), h[:, 0]  # logits per position, the DIST representation


def token_batches(lengths, max_tokens=65536):
    """Index groups of similar length whose padded size stays under max_tokens (long BGL windows, short HDFS ones)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    groups, current, width = [], [], 0
    for i in order:
        w = max(width, lengths[i] + 1)
        if current and w * (len(current) + 1) > max_tokens:
            groups.append(current)
            current, w = [], lengths[i] + 1
        current.append(i)
        width = w
    if current:
        groups.append(current)
    return groups


def batch(seqs, device):
    """[DIST] + keys, padded."""
    width = max(len(s) for s in seqs) + 1
    out = torch.full((len(seqs), width), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, 0] = DIST
        out[i, 1:len(s) + 1] = torch.tensor(s, dtype=torch.long)
    return out.to(device)


def mask_tokens(tokens, ratio, generator):
    """Replace a ratio of the real keys (never DIST or padding) by MASK; at least one per sequence."""
    real = tokens >= SPECIAL - 1  # UNK counts as a real key
    real[:, 0] = False
    noise = torch.rand(tokens.shape, generator=generator, device="cpu").to(tokens.device)
    noise[~real] = 2.0
    masked = (noise < ratio) & real
    first = noise.argmin(dim=1)  # the most "maskable" key, so every sequence has one
    masked[torch.arange(len(tokens)), first] |= real[torch.arange(len(tokens)), first]
    inputs = tokens.clone()
    inputs[masked] = MASK
    return inputs, masked


def train(model, seqs, val_seqs, epochs=100, mask_ratio=0.5, alpha=0.1, lr=1e-3, batch_size=256, patience=10,
          seed=0, device="cuda", log=print):
    """MLKP + alpha * VHM. The centre is the mean DIST vector of the training set, recomputed every epoch."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    pieces = [c for s in seqs for c in chunks(s)]
    val_pieces = [c for s in val_seqs for c in chunks(s)]
    center = None
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(epochs):
        center = dist_center(model, pieces, device)
        model.train()
        order = torch.randperm(len(pieces), generator=gen).tolist()
        for i in range(0, len(order), batch_size):
            tokens = batch([pieces[j] for j in order[i:i + batch_size]], device)  # training: small random batches
            inputs, masked = mask_tokens(tokens, mask_ratio, gen)
            logits, h = model(inputs)
            loss = F.cross_entropy(logits[masked], tokens[masked]) + alpha * ((h - center) ** 2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = mlkp_loss(model, val_pieces, mask_ratio, device, seed)
        if val < best - 1e-4:
            best, waited = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if epoch % 5 == 0:
            log(f"  epoch {epoch}: validation masked-key loss {val:.4f}")
        if waited >= patience:
            break
    model.load_state_dict(best_state)
    return dist_center(model, pieces, device)


@torch.no_grad()
def dist_center(model, pieces, device):
    model.eval()
    total = None
    for idx in token_batches([len(p) for p in pieces]):
        _, h = model(batch([pieces[j] for j in idx], device))
        total = h.sum(0) if total is None else total + h.sum(0)
    return total / len(pieces)


@torch.no_grad()
def mlkp_loss(model, pieces, ratio, device, seed):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    losses, n = 0.0, 0
    for idx in token_batches([len(p) for p in pieces]):
        tokens = batch([pieces[j] for j in idx], device)
        inputs, masked = mask_tokens(tokens, ratio, gen)
        logits, _ = model(inputs)
        losses += F.cross_entropy(logits[masked], tokens[masked], reduction="sum").item()
        n += int(masked.sum())
    return losses / max(n, 1)


@torch.no_grad()
def score(model, seqs, center, g_values, mask_ratio=0.5, device="cuda", seed=0):
    """For every sequence: misses for each g (masked keys not in the top-g predictions) and the VHM distance.

    The same random masks are used for every g, so tuning g doesn't change what was masked.
    """
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    owner, pieces = [], []
    for i, s in enumerate(seqs):
        for c in chunks(s):
            owner.append(i)
            pieces.append(c)
    owner = np.array(owner)
    misses = {g: np.zeros(len(seqs), dtype=np.int64) for g in g_values}
    distance = np.zeros(len(seqs))
    top = max(g_values)
    for idx in token_batches([len(p) for p in pieces]):
        idx = np.array(idx)
        tokens = batch([pieces[j] for j in idx], device)
        inputs, masked = mask_tokens(tokens, mask_ratio, gen)
        logits, h = model(inputs)
        ranked = logits.topk(min(top, logits.shape[-1]), dim=-1).indices
        hit_rank = (ranked == tokens.unsqueeze(-1)).float().argmax(-1)
        found = (ranked == tokens.unsqueeze(-1)).any(-1)
        d = ((h - center) ** 2).sum(1).cpu().numpy()
        np.maximum.at(distance, owner[idx], d)
        for g in g_values:
            miss = masked & ~(found & (hit_rank < g))
            np.add.at(misses[g], owner[idx], miss.sum(1).cpu().numpy())
    return misses, distance


@torch.no_grad()
def explain(model, seq, top=3, device="cuda"):
    """Mask one key at a time: the rank of the real key among the predictions, and the model's top guesses.
    Rank 1 is what the model expected; a key it ranks low (or UNK) is what made the sequence look odd."""
    model.eval()
    piece = seq[: MAX_LEN - 1]
    tokens = batch([piece] * len(piece), device)
    positions = torch.arange(len(piece), device=tokens.device)
    inputs = tokens.clone()
    inputs[positions, positions + 1] = MASK
    logits, _ = model(inputs)
    logits = logits[positions, positions + 1]
    truth = tokens[positions, positions + 1]
    rank = (logits > logits.gather(1, truth.unsqueeze(1))).sum(1) + 1
    rank = torch.where(truth == UNK, torch.full_like(rank, logits.shape[1]), rank)
    return rank.tolist(), logits.topk(top, -1).indices.tolist()
