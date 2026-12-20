"""NCF-MLP dengan kepribadian Soft-labeled, untuk AC4 (protokol replikasi; docs/ac4.md, 20 Des 2026).

Implementasi ulang Lu dan Kan 2023 dengan hiperparameter He dkk. 2017 (paper tidak menyebutnya):
embedding 16, MLP [64, 32, 16, 8] ReLU, satu logit, BCE, 4 negatif latih per positif per epoch,
Adam 0,001, batch 256. Soft-labeled: softmax atas lima skor mentah -> bobot rata-rata lima vektor
sifat 4 dimensi yang dipelajari, digabung dengan embedding pengguna.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EMB_DIM, TRAIT_DIM, LAYERS = 16, 4, (64, 32, 16, 8)
N_TRAIN_NEG, LR, BATCH, MAX_EPOCHS = 4, 1e-3, 256, 30
N_EVAL_NEG, TEST_NEG_SEED, VAL_NEG_SEED = 99, 42, 43
KS = (3, 5, 10)


# ---------------------------------------------------------------- data

@dataclass
class LooData:
    users: list                 # userid urut menaik; indeks pengguna = posisi
    items: np.ndarray           # movieId urut menaik; indeks film = posisi
    train_full: np.ndarray      # (n, 2) [u, i]: semua kecuali film terakhir
    train_val: np.ndarray       # (n, 2) [u, i]: semua kecuali dua film terakhir
    val_item: np.ndarray        # (n_users,) film kedua dari akhir
    test_item: np.ndarray       # (n_users,) film terakhir
    rated: list                 # per pengguna: set indeks film yang pernah dirating (semua)


def leave_last_out(ratings: pd.DataFrame, users) -> LooData:
    """``ratings`` terdeduplikasi. Urutan per pengguna (t, movieId); uji = terakhir, validasi = kedua dari akhir."""
    users = sorted(users)
    r = ratings[ratings["userid"].isin(set(users))]
    if r.duplicated(["userid", "movieId"]).any():
        raise ValueError("rating belum dideduplikasi")
    r = r.sort_values(["userid", "t", "movieId"], kind="mergesort")
    items = np.array(sorted(ratings["movieId"].unique()), dtype=np.int64)
    uidx = {u: k for k, u in enumerate(users)}
    ui = r["userid"].map(uidx).to_numpy(np.int64)
    ii = np.searchsorted(items, r["movieId"].to_numpy(np.int64))
    pos_from_end = r.groupby("userid", sort=False).cumcount(ascending=False).to_numpy()
    if (r.groupby("userid").size() < 3).any():
        raise ValueError("butuh minimal 3 rating per pengguna")
    pairs = np.column_stack([ui, ii])
    test_item = np.empty(len(users), np.int64)
    val_item = np.empty(len(users), np.int64)
    test_item[ui[pos_from_end == 0]] = ii[pos_from_end == 0]
    val_item[ui[pos_from_end == 1]] = ii[pos_from_end == 1]
    rated = [set() for _ in users]
    for u, i in pairs:
        rated[u].add(int(i))
    return LooData(users, items, pairs[pos_from_end >= 1], pairs[pos_from_end >= 2], val_item, test_item, rated)


def eval_negatives(rated: list, n_items: int, seed: int, n: int = N_EVAL_NEG) -> np.ndarray:
    """(n_users, n) negatif per pengguna (urut indeks pengguna = userid menaik): seragam tanpa
    pengembalian dari film yang belum pernah dirating pengguna itu. Satu generator untuk semua pengguna."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(rated), n), np.int64)
    for u, seen in enumerate(rated):
        got, taken = [], set()
        while len(got) < n:
            for x in rng.integers(0, n_items, size=2 * n):
                x = int(x)
                if x not in seen and x not in taken:
                    taken.add(x)
                    got.append(x)
                    if len(got) == n:
                        break
        out[u] = got
    return out


def train_negatives(pairs: np.ndarray, n_items: int, rng, k: int = N_TRAIN_NEG) -> np.ndarray:
    """k negatif per positif, dari film yang tidak ada di data latih pengguna itu (diambil ulang tiap epoch)."""
    keys = np.sort(pairs[:, 0] * n_items + pairs[:, 1])
    u = np.repeat(pairs[:, 0], k)
    neg = rng.integers(0, n_items, size=len(u))
    bad = np.isin(u * n_items + neg, keys, assume_unique=False)
    while bad.any():
        neg[bad] = rng.integers(0, n_items, size=int(bad.sum()))
        bad = np.isin(u * n_items + neg, keys)
    return np.column_stack([u, neg])


def trait_matrix(users, pmap: dict) -> np.ndarray:
    return np.vstack([pmap[u] for u in users]).astype(np.float32)


# ---------------------------------------------------------------- metrik

def rank_of_positive(pos_score: np.ndarray, neg_scores: np.ndarray) -> np.ndarray:
    """Jumlah negatif dengan skor >= positif (seri merugikan positif)."""
    return (neg_scores >= pos_score[:, None]).sum(axis=1)


def metrics_from_rank(rank: np.ndarray, ks=KS) -> pd.DataFrame:
    rank = np.asarray(rank)
    out = {}
    for k in ks:
        hit = rank < k
        out[f"HR@{k}"] = hit.astype(float)
        out[f"NDCG@{k}"] = np.where(hit, 1.0 / np.log2(rank + 2.0), 0.0)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- model

def build_model(n_users: int, n_items: int, traits: np.ndarray | None):
    import torch
    from torch import nn

    class NCF(nn.Module):
        def __init__(self):
            super().__init__()
            self.user = nn.Embedding(n_users, EMB_DIM)
            self.item = nn.Embedding(n_items, EMB_DIM)
            d = 2 * EMB_DIM
            if traits is not None:
                self.register_buffer("traits", torch.as_tensor(traits, dtype=torch.float32))
                self.trait_vecs = nn.Parameter(torch.randn(traits.shape[1], TRAIT_DIM) * 0.01)
                d += TRAIT_DIM
            else:
                self.traits = None
            layers = []
            for h in LAYERS:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers)
            self.out = nn.Linear(d, 1)

        def forward(self, u, i):
            parts = [self.user(u), self.item(i)]
            if self.traits is not None:
                w = torch.softmax(self.traits[u], dim=1)           # Soft-labeled: softmax skor mentah
                parts.insert(1, w @ self.trait_vecs)
            return self.out(self.mlp(torch.cat(parts, dim=1))).squeeze(1)

    return NCF()


def score(model, users: np.ndarray, items: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    """Skor untuk matriks (n_users, m) film per pengguna."""
    import torch

    model.eval()
    n, m = items.shape
    out = np.empty((n, m), np.float32)
    with torch.no_grad():
        for s in range(0, n, batch):
            u = torch.as_tensor(np.repeat(users[s:s + batch], m), device=device)
            i = torch.as_tensor(items[s:s + batch].ravel(), device=device)
            out[s:s + batch] = model(u, i).float().cpu().numpy().reshape(-1, m)
    return out


def evaluate(model, pos: np.ndarray, neg: np.ndarray, device) -> pd.DataFrame:
    """Metrik per pengguna (urut indeks pengguna) untuk 1 positif + negatif."""
    users = np.arange(len(pos))
    s = score(model, users, np.column_stack([pos, neg]), device)
    return metrics_from_rank(rank_of_positive(s[:, 0], s[:, 1:]))


def _epoch_batches(pairs: np.ndarray, n_items: int, rng):
    """Satu epoch: positif + 4 negatif baru per positif, diacak. Mengembalikan (u, i, y) urut batch."""
    neg = train_negatives(pairs, n_items, rng)
    x = np.vstack([pairs, neg])
    y = np.r_[np.ones(len(pairs), np.float32), np.zeros(len(neg), np.float32)]
    perm = rng.permutation(len(x))
    return x[perm, 0], x[perm, 1], y[perm]


def train(pairs: np.ndarray, n_users: int, n_items: int, traits, seed: int, epochs: int, device,
          on_epoch=None, use_graph: bool | None = None):
    """Latih dari awal. ``on_epoch(epoch, model)`` dipanggil setelah setiap epoch (untuk validasi).

    Di GPU, satu langkah (forward, backward, Adam) direkam sebagai CUDA graph lalu diputar ulang.
    Operasinya sama dengan langkah biasa; ini hanya mengurangi overhead peluncuran kernel
    (sekitar 2 ms -> 0,2 ms per batch). Batch terakhir yang lebih kecil punya graph sendiri.
    """
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(n_users, n_items, traits).to(device)
    if use_graph is None:
        use_graph = str(device).startswith("cuda")
    opt = torch.optim.Adam(model.parameters(), lr=LR, **({"fused": True, "capturable": True} if use_graph else {}))
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def eager(u, i, y):
        opt.zero_grad(set_to_none=False)
        loss_fn(model(u, i), y).backward()
        opt.step()

    graphs = {}

    def capture(size):
        st = (torch.zeros(size, dtype=torch.long, device=device), torch.zeros(size, dtype=torch.long, device=device),
              torch.zeros(size, device=device))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            opt.zero_grad(set_to_none=False)          # gradien dipakai bersama oleh kedua graph
            loss_fn(model(st[0], st[1]), st[2]).backward()
            opt.step()
        graphs[size] = (g, st)

    model.train()
    for ep in range(1, epochs + 1):
        u, i, y = _epoch_batches(pairs, n_items, rng)
        U = torch.as_tensor(u, device=device)
        I = torch.as_tensor(i, device=device)
        Y = torch.as_tensor(y, device=device)
        starts = list(range(0, len(u), BATCH))
        k0 = 0
        if use_graph and not graphs:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):                   # pemanasan = 3 langkah nyata pertama
                for s in starts[:3]:
                    eager(U[s:s + BATCH], I[s:s + BATCH], Y[s:s + BATCH])
            torch.cuda.current_stream().wait_stream(side)
            k0 = 3
            for size in {min(BATCH, len(u) - s) for s in starts}:
                capture(size)
        for s in starts[k0:]:
            if use_graph:
                g, st = graphs[min(BATCH, len(u) - s)]
                st[0].copy_(U[s:s + BATCH])
                st[1].copy_(I[s:s + BATCH])
                st[2].copy_(Y[s:s + BATCH])
                g.replay()
            else:
                eager(U[s:s + BATCH], I[s:s + BATCH], Y[s:s + BATCH])
        if on_epoch is not None:
            on_epoch(ep, model)
            model.train()
    if use_graph:
        torch.cuda.synchronize()
    return model


def select_epoch(curves: list) -> int:
    """Epoch (1-based) dengan rata-rata NDCG@10 validasi tertinggi atas seed; seri -> epoch terkecil."""
    mean = np.mean(np.asarray(curves, dtype=float), axis=0)
    return int(np.flatnonzero(mean == mean.max())[0] + 1)
