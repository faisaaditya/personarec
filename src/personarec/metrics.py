"""Metrik ranking per pengguna dan bootstrap (keputusan 19 Des 2026, docs/baseline_popularity.md).

Semua fungsi menerima daftar rekomendasi (urut) dan ``test``: dict movieId -> rating
untuk film uji pengguna itu (sudah dibatasi ke item terlihat untuk versi 'seen').
"""

from __future__ import annotations

import numpy as np

from personarec.split import RELEVANT_THRESHOLD

N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 42
CI_LEVEL = 0.95


def _relevant(test: dict) -> set:
    return {m for m, r in test.items() if r >= RELEVANT_THRESHOLD}


def ndcg_at_k(recs, test: dict, k: int) -> float:
    """Gain = rating film uji (film lain 0); diskon log2(posisi + 1); IDCG dari rating uji."""
    dcg = sum(test.get(m, 0.0) / np.log2(i + 2) for i, m in enumerate(recs[:k]))
    ideal = sorted(test.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def recall_at_k(recs, test: dict, k: int) -> float:
    rel = _relevant(test)
    return len(rel & set(recs[:k])) / len(rel) if rel else 0.0


def hr_at_k(recs, test: dict, k: int) -> float:
    return float(bool(_relevant(test) & set(recs[:k])))


def ap_at_k(recs, test: dict, k: int = 10) -> float:
    """Jumlah precision@i pada posisi relevan, dibagi min(jumlah relevan, k)."""
    rel = _relevant(test)
    if not rel:
        return 0.0
    hits, total = 0, 0.0
    for i, m in enumerate(recs[:k]):
        if m in rel:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(rel), k)


METRICS = {
    "NDCG@3": lambda r, t: ndcg_at_k(r, t, 3),
    "NDCG@5": lambda r, t: ndcg_at_k(r, t, 5),
    "NDCG@10": lambda r, t: ndcg_at_k(r, t, 10),
    "HR@3": lambda r, t: hr_at_k(r, t, 3),
    "HR@5": lambda r, t: hr_at_k(r, t, 5),
    "HR@10": lambda r, t: hr_at_k(r, t, 10),
    "Recall@10": lambda r, t: recall_at_k(r, t, 10),
    "MAP@10": lambda r, t: ap_at_k(r, t, 10),
}


def bootstrap_indices(n: int, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """Indeks resample pengguna (n_boot x n). Dipakai bersama oleh semua metrik dan, untuk
    perbandingan berpasangan, oleh kedua model, sehingga resample-nya sama."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ci(values, idx: np.ndarray | None = None, level: float = CI_LEVEL) -> dict:
    """Rata-rata dan interval persentil untuk nilai per pengguna."""
    v = np.asarray(values, dtype=float)
    if idx is None:
        idx = bootstrap_indices(len(v))
    means = v[idx].mean(axis=1)
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return {"mean": float(v.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_users": int(len(v))}


def paired_bootstrap_diff(a, b, idx: np.ndarray | None = None, level: float = CI_LEVEL) -> dict:
    """Selisih a − b per pengguna (urutan pengguna harus sama) dengan bootstrap berpasangan."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a dan b harus untuk pengguna yang sama, urutan sama")
    return bootstrap_ci(a - b, idx, level)
