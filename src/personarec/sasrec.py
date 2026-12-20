"""SASRec, implementasi ulang Kang dan McAuley 2018 untuk AC3 (docs/ac3.md, 20 Des 2026).

Setelan asli ML-1M: d = 50, 2 blok, 1 head, dropout 0,2, maxlen 200, BCE dengan 1 negatif per posisi,
Adam lr 0,001 (beta 0,9 dan 0,98), batch 128. Bukan kode skripsi (skripsi tidak punya kode SASRec).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

D, BLOCKS, HEADS, DROPOUT, MAXLEN = 50, 2, 1, 0.2, 200
LR, BETAS, BATCH = 1e-3, (0.9, 0.98), 128
MAX_EPOCHS, PATIENCE = 200, 10


class Vocab:
    """movieId <-> indeks 1..V (0 = padding), dari film di data fit."""

    def __init__(self, movie_ids):
        self.items = np.array(sorted(set(int(m) for m in movie_ids)), dtype=np.int64)

    def __len__(self):
        return len(self.items)

    def encode(self, movie_ids) -> np.ndarray:
        m = np.asarray(movie_ids, dtype=np.int64)
        pos = np.searchsorted(self.items, m)
        ok = (pos < len(self.items)) & (self.items[np.minimum(pos, len(self.items) - 1)] == m)
        return np.where(ok, pos + 1, 0)


def sequences(fit: pd.DataFrame) -> dict:
    """userid -> list movieId urut (t, movieId)."""
    f = fit.sort_values(["userid", "t", "movieId"], kind="mergesort")
    return {u: g["movieId"].tolist() for u, g in f.groupby("userid", sort=True)}


def left_pad(seq: np.ndarray, n: int = MAXLEN) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.int64)[-n:]
    out = np.zeros(n, dtype=np.int64)
    if len(seq):
        out[-len(seq):] = seq
    return out


def training_arrays(seqs: dict, vocab: Vocab):
    """Per pengguna dengan >= 2 film: (input, positif) left-padded panjang MAXLEN, dan set film pengguna."""
    inp, pos, owned = [], [], []
    for u in sorted(seqs):
        s = vocab.encode(seqs[u])
        s = s[s > 0]
        if len(s) < 2:
            continue
        inp.append(left_pad(s[:-1]))
        pos.append(left_pad(s[1:]))
        owned.append(np.unique(s))
    return np.vstack(inp), np.vstack(pos), owned


def sample_negatives(pos: np.ndarray, owned: list, n_items: int, rng) -> np.ndarray:
    """Satu negatif per posisi non-padding, seragam dari 1..V di luar film pengguna."""
    neg = np.zeros_like(pos)
    for r in range(len(pos)):
        mask = pos[r] > 0
        k = int(mask.sum())
        cand = rng.integers(1, n_items + 1, size=k)
        bad = np.isin(cand, owned[r])
        while bad.any():
            cand[bad] = rng.integers(1, n_items + 1, size=int(bad.sum()))
            bad = np.isin(cand, owned[r])
        neg[r, mask] = cand
    return neg


def build_model(n_items: int):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(D, eps=1e-8)
            self.attn = nn.MultiheadAttention(D, HEADS, dropout=DROPOUT, batch_first=True)
            self.ln2 = nn.LayerNorm(D, eps=1e-8)
            self.ff = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(D, D), nn.Dropout(DROPOUT))

        def forward(self, x, causal, pad):
            q = self.ln1(x)
            a, _ = self.attn(q, x, x, attn_mask=causal, need_weights=False)
            x = q + a                                   # seperti kode asli: residu dari query ter-normalisasi
            x = x + self.ff(self.ln2(x))
            return x * pad

    class SASRec(nn.Module):
        def __init__(self):
            super().__init__()
            self.item = nn.Embedding(n_items + 1, D, padding_idx=0)
            self.pos = nn.Embedding(MAXLEN, D)
            self.drop = nn.Dropout(DROPOUT)
            self.blocks = nn.ModuleList([Block() for _ in range(BLOCKS)])
            self.ln = nn.LayerNorm(D, eps=1e-8)
            self.register_buffer("causal", torch.triu(torch.ones(MAXLEN, MAXLEN, dtype=torch.bool), 1))

        def encode(self, seq):
            pad = (seq > 0).unsqueeze(-1).float()
            pos = torch.arange(seq.shape[1], device=seq.device).unsqueeze(0)
            x = self.drop(self.item(seq) * D ** 0.5 + self.pos(pos)) * pad
            for b in self.blocks:
                x = b(x, self.causal, pad)
            return self.ln(x)

        def forward(self, seq, pos_items, neg_items):
            h = self.encode(seq)
            return (h * self.item(pos_items)).sum(-1), (h * self.item(neg_items)).sum(-1)

        def last_scores(self, seq):
            """Skor semua film (indeks 1..V) dari posisi terakhir."""
            h = self.encode(seq)[:, -1, :]
            return h @ self.item.weight[1:].T

    return SASRec()


def train_epoch(model, opt, inp, pos, owned, n_items, rng, device):
    import torch

    model.train()
    neg = sample_negatives(pos, owned, n_items, rng)
    order = rng.permutation(len(inp))
    bce = torch.nn.BCEWithLogitsLoss()
    for s in range(0, len(order), BATCH):
        b = order[s:s + BATCH]
        x = torch.as_tensor(inp[b], device=device)
        p = torch.as_tensor(pos[b], device=device)
        n = torch.as_tensor(neg[b], device=device)
        pl, nl = model(x, p, n)
        m = p > 0
        loss = bce(pl[m], torch.ones_like(pl[m])) + bce(nl[m], torch.zeros_like(nl[m]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def recommend_all(model, histories: dict, excluded: dict, vocab: Vocab, device, k: int = 10, batch: int = 256) -> dict:
    """userid -> top-k movieId (skor menurun, seri -> movieId menaik), tanpa film yang dikeluarkan."""
    import torch

    model.eval()
    users = sorted(histories)
    out = {}
    with torch.no_grad():
        for s in range(0, len(users), batch):
            us = users[s:s + batch]
            enc = [vocab.encode(histories[u]) for u in us]
            seq = np.vstack([left_pad(e[e > 0]) for e in enc])
            sc = model.last_scores(torch.as_tensor(seq, device=device)).float().cpu().numpy()
            for row, u in zip(sc, us):
                ex = vocab.encode(list(excluded[u]))
                row = row.copy()
                row[ex[ex > 0] - 1] = -np.inf
                top = np.lexsort((vocab.items, -row))[:k]           # movieId menaik untuk seri
                out[u] = [int(m) for m in vocab.items[top]]
    return out


def fit(fit_ratings: pd.DataFrame, seed: int, epochs: int, device, on_epoch=None):
    """Latih dari awal selama ``epochs``; ``on_epoch(ep, model, vocab) -> bool`` (True = berhenti)."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    seqs = sequences(fit_ratings)
    vocab = Vocab(fit_ratings["movieId"])
    inp, pos, owned = training_arrays(seqs, vocab)
    model = build_model(len(vocab)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS)
    for ep in range(1, epochs + 1):
        train_epoch(model, opt, inp, pos, owned, len(vocab), rng, device)
        if on_epoch is not None and on_epoch(ep, model, vocab):
            break
    return model, vocab


class EarlyStop:
    """Patience pada nilai validasi; menyimpan epoch terbaik (seri -> epoch lebih awal)."""

    def __init__(self, patience: int = PATIENCE):
        self.patience, self.best, self.best_epoch, self.history = patience, -np.inf, 0, []

    def update(self, ep: int, value: float) -> bool:
        self.history.append(value)
        if value > self.best:
            self.best, self.best_epoch = value, ep
        return ep - self.best_epoch >= self.patience
