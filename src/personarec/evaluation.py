"""Set evaluasi protokol PersonaRec (PRD v8 + perubahan 19 Des 2026).

Menyiapkan data evaluasi dan menjalankan metrik (personarec.metrics):
- segmen: ``warm``, ``cold_k0``, ``cold_k5`` (cold_k0 dan cold_k5 berbagi uji yang sama);
- uji: 5 rating terakhir (lihat split.py); relevan = rating >= 4,0;
- film yang dikeluarkan dari kandidat (aturan 6 / D18): semua film yang dirating
  pengguna itu di luar 5 uji (setelah deduplikasi);
- item terlihat: movieId yang punya rating di latih hangat (t < T);
- eligibility dua versi: semua item, dan hanya item terlihat.

Keputusan yang tidak tertulis di PRD (metrik, versi item terlihat, katalog) ada di
docs/baseline_popularity.md (19 Des 2026).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from personarec.split import RELEVANT_THRESHOLD, Split

SEGMENTS = ("warm", "cold_k0", "cold_k5")


@dataclass(frozen=True)
class EvalSet:
    segment: str
    test: pd.DataFrame               # userid, movieId, rating, t (+ kolom lain), hanya pengguna di segmen
    excluded: dict                   # userid -> frozenset movieId yang dikeluarkan dari kandidat
    seen_items: frozenset            # movieId di latih hangat
    context: pd.DataFrame | None     # konteks K=5 (hanya cold_k5)

    def eligible_users(self, version: str) -> list:
        """version: 'all' (semua item) atau 'seen' (hanya item terlihat). Urut userid."""
        rel = self.test["rating"] >= RELEVANT_THRESHOLD
        if version == "seen":
            rel &= self.test["movieId"].isin(self.seen_items)
        elif version != "all":
            raise ValueError(version)
        return sorted(self.test.loc[rel, "userid"].unique())


def _excluded(user_ratings: pd.DataFrame, test: pd.DataFrame) -> dict:
    test_films = test.groupby("userid")["movieId"].agg(frozenset)
    all_films = user_ratings.groupby("userid")["movieId"].agg(frozenset)
    return {u: all_films[u] - test_films[u] for u in test_films.index}


def build_eval_sets(split: Split, ratings: pd.DataFrame) -> dict[str, EvalSet]:
    """``ratings`` harus rating terdeduplikasi yang sama dengan yang dipakai untuk ``split``."""
    if ratings.duplicated(["userid", "movieId"]).any():
        raise ValueError("rating belum dideduplikasi (load_ratings_dedup)")
    seen = frozenset(split.warm_train["movieId"])

    wt = split.warm_test
    warm = EvalSet("warm", wt, _excluded(ratings[ratings["userid"].isin(set(wt["userid"]))], wt), seen, None)

    ct = split.cold_test
    cold_ex = _excluded(ratings[ratings["userid"].isin(set(split.cold_users))], ct)
    return {
        "warm": warm,
        "cold_k0": EvalSet("cold_k0", ct, cold_ex, seen, None),
        "cold_k5": EvalSet("cold_k5", ct, cold_ex, seen, split.cold_context),
    }


def training_ratings(split: Split) -> pd.DataFrame:
    """Satu-satunya data rating yang boleh dipakai untuk fitting (PRD Split 1, 3, 8):
    rating pengguna hangat dengan t < T. Diperiksa ulang di sini."""
    tr = split.warm_train
    if (tr["t"] >= split.T).any():
        raise AssertionError("ada rating >= T di data latih")
    if set(tr["userid"]) & set(split.cold_users):
        raise AssertionError("ada rating pengguna cold start di data latih")
    return tr


def user_test_dict(es: EvalSet, version: str) -> dict:
    """userid -> {movieId: rating} untuk pengguna eligible versi ``version``.
    Versi 'seen': film uji yang tidak terlihat di latih dibuang (keputusan 19 Des 2026)."""
    t = es.test
    if version == "seen":
        t = t[t["movieId"].isin(es.seen_items)]
    users = set(es.eligible_users(version))
    t = t[t["userid"].isin(users)]
    return {u: dict(zip(g["movieId"], g["rating"])) for u, g in t.groupby("userid")}


def evaluate(recommend, es: EvalSet, version: str, k: int = 10) -> tuple[pd.DataFrame, dict]:
    """``recommend(userid, excluded, k) -> list[movieId]``.

    Mengembalikan (nilai metrik per pengguna eligible, urut userid; daftar rekomendasi).
    """
    from personarec.metrics import METRICS

    tests = user_test_dict(es, version)
    rows, recs_all = [], {}
    for u in sorted(tests):
        recs = recommend(u, es.excluded[u], k)
        if len(recs) != len(set(recs)) or set(recs) & es.excluded[u]:
            raise AssertionError(f"rekomendasi tidak sah untuk {u}")
        recs_all[u] = recs
        rows.append({"userid": u, **{name: f(recs, tests[u]) for name, f in METRICS.items()}})
    return pd.DataFrame(rows), recs_all


def validation_split(split: Split, q: float = 0.8) -> tuple[Split, pd.DataFrame]:
    """Split validasi di dalam data latih saja (pemilihan hiperparameter, docs/itemknn.md).

    T_val = kuantil q timestamp latih; fit pada t < T_val; uji validasi = 5 rating
    terakhir dengan T_val <= t < T. Hanya ``training_ratings(split)`` yang dibaca, jadi
    rating >= T dan rating pengguna cold start tidak pernah tersentuh.
    Mengembalikan (split validasi, rating latih) untuk ``build_eval_sets``.
    """
    import numpy as np

    from personarec.split import apply_split, compute_T

    tr = training_ratings(split)
    t_val = compute_T(tr, q)
    users = np.array(sorted(tr["userid"].unique()), dtype=object)
    return apply_split(tr, np.array([], dtype=object), users, t_val), tr


def history_from(df: pd.DataFrame) -> dict:
    """userid -> list movieId (riwayat untuk model berbasis item)."""
    return {u: g["movieId"].tolist() for u, g in df.groupby("userid")}
