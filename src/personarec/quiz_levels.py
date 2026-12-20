"""Pembulatan skor kuis ke tingkat (D12, AC10; keputusan 20 Des 2026, docs/ac10.md).

Batas tingkat = kuantil skor mentah pengguna latih per sifat. Nilai yang sama dengan batas
masuk tingkat bawah: tingkat = jumlah batas yang < x (rendah jika x <= q1, dst.).
Nilai yang mewakili tiap tingkat = median skor mentah pengguna latih di tingkat itu.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from personarec.quiz import TRAITS


@dataclass(frozen=True)
class Levels:
    n_levels: int
    cuts: np.ndarray          # (5 sifat, n_levels - 1)
    values: np.ndarray        # (5 sifat, n_levels); NaN untuk tingkat kosong
    sizes: np.ndarray         # (5 sifat, n_levels) jumlah pengguna latih per tingkat

    def level(self, vector) -> np.ndarray:
        v = np.asarray(vector, dtype=np.float64)
        return np.array([np.searchsorted(self.cuts[j], v[j], side="left") for j in range(len(TRAITS))])

    def round(self, vector) -> np.ndarray:
        lv = self.level(vector)
        out = self.values[np.arange(len(TRAITS)), lv]
        if np.isnan(out).any():
            raise AssertionError("tingkat kosong terpakai")
        return out

    def summary(self) -> dict:
        return {t: {"cuts": self.cuts[j].tolist(), "values": self.values[j].tolist(),
                    "sizes": self.sizes[j].astype(int).tolist()} for j, t in enumerate(TRAITS)}


def fit_levels(train_vectors, n_levels: int) -> Levels:
    """``train_vectors``: (n pengguna latih, 5) skor mentah."""
    X = np.asarray(train_vectors, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(TRAITS) or np.isnan(X).any():
        raise ValueError("butuh matriks (n, 5) tanpa NaN")
    qs = np.arange(1, n_levels) / n_levels
    cuts = np.quantile(X, qs, axis=0).T                       # (5, n_levels - 1)
    values = np.full((len(TRAITS), n_levels), np.nan)
    sizes = np.zeros((len(TRAITS), n_levels))
    for j in range(len(TRAITS)):
        lv = np.searchsorted(cuts[j], X[:, j], side="left")
        for k in range(n_levels):
            sel = X[lv == k, j]
            sizes[j, k] = len(sel)
            if len(sel):
                values[j, k] = float(np.median(sel))
    return Levels(n_levels, cuts, values, sizes)


def rounded_map(pmap: dict, users, levels: Levels) -> dict:
    """Salinan ``pmap`` dengan vektor ``users`` dibulatkan; pengguna lain tidak berubah."""
    out = dict(pmap)
    for u in users:
        out[u] = levels.round(pmap[u])
    return out
