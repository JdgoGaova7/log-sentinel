"""The paper's baselines, trained on the same normal sequences: PCA and Isolation Forest on key counts
(He et al., 2016's setup) and DeepLog (Du et al., 2017), an LSTM that predicts the next key."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from torch import nn


def counts(seqs, n_keys):
    """One row per sequence, how many times each key appears (UNK included)."""
    m = np.zeros((len(seqs), n_keys), dtype=np.float32)
    for i, s in enumerate(seqs):
        np.add.at(m[i], s, 1)
    return m


def pca_scores(train, others, variance=0.95):
    """Squared prediction error: how much of a sequence's counts falls outside the normal subspace."""
    mean = train.mean(0)
    pca = PCA(n_components=variance, svd_solver="full").fit(train - mean)
    residuals = [(x - mean) - pca.inverse_transform(pca.transform(x - mean)) for x in others]
    return [(r ** 2).sum(1) for r in residuals]


def iforest_scores(train, others, seed=0):
    forest = IsolationForest(n_estimators=200, random_state=seed).fit(train)
    return [-forest.score_samples(x) for x in others]


class DeepLog(nn.Module):
    def __init__(self, n_keys, hidden=64, layers=2):
        super().__init__()
        self.embed = nn.Embedding(n_keys, 32)
        self.lstm = nn.LSTM(32, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, n_keys)

    def forward(self, x):
        h, _ = self.lstm(self.embed(x))
        return self.out(h[:, -1])


def windows(seq, h):
    """(previous h keys, next key) pairs; short sequences are left-padded with 0."""
    padded = [0] * h + list(seq)
    return [(padded[i:i + h], padded[i + h]) for i in range(len(seq))]


def train_deeplog(train_seqs, n_keys, h=10, epochs=30, device="cuda", seed=0):
    torch.manual_seed(seed)
    pairs = [p for s in train_seqs for p in windows(s, h)]
    x = torch.tensor([p[0] for p in pairs], device=device)
    y = torch.tensor([p[1] for p in pairs], device=device)
    model = DeepLog(n_keys).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        order = torch.randperm(len(x), device=device)
        for i in range(0, len(x), 2048):
            idx = order[i:i + 2048]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def deeplog_misses(model, seqs, g_values, h=10, device="cuda", batch=8192):
    """Per sequence and g: how many keys were not among the top-g predicted next keys."""
    model.eval()
    owner, xs, ys = [], [], []
    for i, s in enumerate(seqs):
        for prev, nxt in windows(s, h):
            owner.append(i)
            xs.append(prev)
            ys.append(nxt)
    owner = np.array(owner)
    misses = {g: np.zeros(len(seqs), dtype=np.int64) for g in g_values}
    top = max(g_values)
    for i in range(0, len(xs), batch):
        x = torch.tensor(xs[i:i + batch], device=device)
        y = torch.tensor(ys[i:i + batch], device=device)
        ranked = model(x).topk(min(top, model.out.out_features), -1).indices
        rank = torch.where(ranked == y.unsqueeze(1), torch.arange(ranked.shape[1], device=device), top).min(1).values
        for g in g_values:
            np.add.at(misses[g], owner[i:i + batch], (rank >= g).cpu().numpy())
    return misses
