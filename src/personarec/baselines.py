"""Baseline (PRD: Pembanding). Saat ini: popularity."""

from __future__ import annotations

import numpy as np
import pandas as pd


class Popularity:
    """Skor = jumlah rating per film di data latih; seri dipecah movieId menaik
    (keputusan 19 Des 2026). Film katalog tanpa rating latih bernilai 0.

    Hanya ``fit`` yang membaca rating, dan hanya rating yang diberikan kepadanya;
    panggil dengan ``evaluation.training_ratings(split)``.
    """

    def fit(self, train: pd.DataFrame, catalog) -> "Popularity":
        counts = train.groupby("movieId").size()
        cat = np.array(sorted(set(catalog)), dtype=np.int64)
        extra = set(counts.index) - set(cat)
        if extra:
            raise ValueError(f"{len(extra)} film latih tidak ada di katalog")
        score = pd.Series(0, index=cat, dtype=np.int64)
        score.loc[counts.index] = counts.to_numpy()
        df = pd.DataFrame({"movieId": cat, "score": score.to_numpy()})
        self.ranking_ = df.sort_values(["score", "movieId"], ascending=[False, True], kind="mergesort")["movieId"].to_numpy()
        self.score_ = score
        return self

    def recommend(self, excluded, k: int = 10) -> list:
        """Top-k dari katalog, tanpa film di ``excluded`` (aturan 6 / D18).
        Sama untuk semua pengguna dan segmen (K = 0 dan K = 5)."""
        out = []
        for m in self.ranking_:
            if m not in excluded:
                out.append(int(m))
                if len(out) == k:
                    break
        return out


class ItemKNN:
    """ItemKNN cosine biner (keputusan 19 Des 2026, docs/itemknn.md).

    ``fit`` hanya membaca rating yang diberikan (panggil dengan data latih). Tetangga
    disimpan sampai ``max_k`` per film, urut kemiripan menurun lalu movieId menaik;
    ``set_k`` memotongnya tanpa fit ulang. Daftar yang kurang dari ``n`` diisi
    urutan popularity dari data fit yang sama.
    """

    def __init__(self, max_k: int = 200, block: int = 1024):
        self.max_k = max_k
        self.block = block
        self.k = max_k

    def fit(self, train: pd.DataFrame, catalog) -> "ItemKNN":
        self.popularity_ = Popularity().fit(train, catalog)
        items = np.array(sorted(train["movieId"].unique()), dtype=np.int64)
        users = np.array(sorted(train["userid"].unique()), dtype=object)
        self.items_ = items
        self.item_pos_ = {int(m): i for i, m in enumerate(items)}
        ui = pd.Index(users).get_indexer(train["userid"])
        ii = pd.Index(items).get_indexer(train["movieId"])
        X = np.zeros((len(users), len(items)), dtype=np.float32)
        X[ui, ii] = 1.0
        norms = np.sqrt(X.sum(axis=0))
        n, kmax = len(items), min(self.max_k, len(items) - 1)
        nbr = np.full((n, kmax), -1, dtype=np.int64)
        sim = np.zeros((n, kmax), dtype=np.float32)
        for s in range(0, n, self.block):
            e = min(s + self.block, n)
            co = X[:, s:e].T @ X                                  # (b, n) co-occurrence
            S = co / np.outer(norms[s:e], norms)
            S[np.arange(e - s), np.arange(s, e)] = 0.0             # tanpa diri sendiri
            order = np.argsort(-S, axis=1, kind="stable")[:, :kmax]  # seri: indeks (movieId) menaik
            vals = np.take_along_axis(S, order, axis=1)
            keep = vals > 0
            nbr[s:e] = np.where(keep, order, -1)
            sim[s:e] = np.where(keep, vals, 0.0)
        self.neighbors_, self.sims_ = nbr, sim
        return self

    def set_k(self, k: int) -> "ItemKNN":
        if k > self.neighbors_.shape[1]:
            raise ValueError(f"k={k} > max_k yang disimpan")
        self.k = k
        return self

    def scores(self, history) -> pd.Series:
        """Skor film (movieId -> skor > 0) dari riwayat (iterable movieId)."""
        pos = [self.item_pos_[m] for m in history if m in self.item_pos_]
        if not pos:
            return pd.Series(dtype=np.float64)
        nb = self.neighbors_[pos, : self.k].ravel()
        sv = self.sims_[pos, : self.k].ravel().astype(np.float64)
        ok = nb >= 0
        acc = np.zeros(len(self.items_), dtype=np.float64)
        np.add.at(acc, nb[ok], sv[ok])
        nz = np.flatnonzero(acc > 0)
        return pd.Series(acc[nz], index=self.items_[nz])

    def recommend(self, history, excluded, n: int = 10) -> tuple[list, int]:
        """(top-n, jumlah film pengisi dari popularity)."""
        sc = self.scores(history)
        sc = sc[~sc.index.isin(list(excluded))]
        df = pd.DataFrame({"movieId": sc.index, "s": sc.to_numpy()})
        ranked = df.sort_values(["s", "movieId"], ascending=[False, True], kind="mergesort")["movieId"]
        out = [int(m) for m in ranked[:n]]
        n_fill = 0
        if len(out) < n:
            taken = set(out) | set(excluded)
            for m in self.popularity_.ranking_:
                if m not in taken:
                    out.append(int(m))
                    n_fill += 1
                    if len(out) == n:
                        break
        return out, n_fill
