"""Generator kandidat dari profil kuis kepribadian (keputusan 19 Des 2026, docs/quiz_candidates.md).

kNN kepribadian: tetangga = pengguna latih dengan kepribadian terdekat (Euclidean pada
skor ter-z-score dengan statistik pengguna latih; seri jarak dipecah userid menaik).
Skor film = jumlah tetangga yang memberi rating >= 4 di data latih; seri dipecah movieId
menaik; daftar pendek diisi popularity. Hanya ``fit`` yang membaca rating.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from personarec.split import RELEVANT_THRESHOLD

TRAITS = ("openness", "agreeableness", "emotional_stability", "conscientiousness", "extraversion")
K_GRID = (10, 50, 100, 200, 500)
MODES = ("personality", "placebo", "none")


def personality_map(personality: pd.DataFrame, users) -> dict:
    """userid -> vektor 5 sifat (float64) untuk ``users``."""
    p = personality.set_index("userid").loc[list(users), list(TRAITS)]
    if p.isna().any().any():
        raise ValueError("ada pengguna tanpa skor kepribadian")
    return {u: row for u, row in zip(p.index, p.to_numpy(dtype=np.float64))}


def placebo_map(pmap: dict, seed: int) -> dict:
    """Permutasi seluruh vektor sifat antar pengguna di ``pmap`` (urut userid), sekali per seed.
    Peta yang sama dipakai di latih dan inferensi."""
    users = sorted(pmap)
    perm = np.random.default_rng(seed).permutation(len(users))
    return {u: pmap[users[i]] for u, i in zip(users, perm)}


def candidate_sources(mode: str) -> tuple:
    """Sumber kandidat per mode. Mode 'none' (tanpa kepribadian) tidak memuat generator kuis."""
    if mode not in MODES:
        raise ValueError(mode)
    base = ("popularity", "itemknn", "content")
    return base if mode == "none" else base + ("quiz",)


class PersonalityKNN:
    def __init__(self, k: int = 50):
        self.k = k

    def fit(self, train: pd.DataFrame, pmap: dict, catalog) -> "PersonalityKNN":
        """``train``: rating latih kumpulan tetangga. ``pmap``: userid -> vektor (asli atau placebo)."""
        from personarec.baselines import Popularity

        self.popularity_ = Popularity().fit(train, catalog)
        self.users_ = np.array(sorted(train["userid"].unique()), dtype=object)
        P = np.stack([pmap[u] for u in self.users_])
        self.mean_, self.std_ = P.mean(axis=0), P.std(axis=0)
        self.Z_ = (P - self.mean_) / self.std_
        liked = train.loc[train["rating"] >= RELEVANT_THRESHOLD, ["userid", "movieId"]]
        self.items_ = np.array(sorted(liked["movieId"].unique()), dtype=np.int64)
        L = np.zeros((len(self.users_), len(self.items_)), dtype=bool)
        L[pd.Index(self.users_).get_indexer(liked["userid"]), pd.Index(self.items_).get_indexer(liked["movieId"])] = True
        self.L_ = L
        self.user_pos_ = {u: i for i, u in enumerate(self.users_)}
        return self

    def set_k(self, k: int) -> "PersonalityKNN":
        self.k = k
        return self

    def neighbors(self, vector, self_id=None) -> np.ndarray:
        """Indeks tetangga (urut jarak menaik lalu userid menaik), tanpa diri sendiri."""
        z = (np.asarray(vector, dtype=np.float64) - self.mean_) / self.std_
        d = np.sqrt(((self.Z_ - z) ** 2).sum(axis=1))
        order = np.lexsort((np.arange(len(d)), d))          # users_ sudah urut userid
        if self_id is not None and self_id in self.user_pos_:
            order = order[order != self.user_pos_[self_id]]
        return order[: self.k]

    def scores(self, vector, self_id=None) -> pd.Series:
        nb = self.neighbors(vector, self_id)
        s = self.L_[nb].sum(axis=0, dtype=np.int64)
        nz = np.flatnonzero(s > 0)
        return pd.Series(s[nz], index=self.items_[nz])

    def recommend(self, vector, excluded, n: int = 10, self_id=None) -> tuple[list, int]:
        """(top-n, jumlah film pengisi dari popularity)."""
        sc = self.scores(vector, self_id)
        sc = sc[~sc.index.isin(list(excluded))]
        order = np.lexsort((sc.index.to_numpy(), -sc.to_numpy()))
        out = [int(m) for m in sc.index.to_numpy()[order[:n]]]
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


def pseudo_cold_split(split, fraction: float = 0.2, seed: int = 42):
    """Validasi pseudo-cold di dalam data latih (docs/quiz_candidates.md).

    Mengembalikan (split validasi: cold = pseudo-cold, warm = kumpulan tetangga, semua t < T;
    rating latih; userid pseudo-cold yang eligible menurut aturan cold start PRD)."""
    from personarec.evaluation import training_ratings
    from personarec.split import MIN_RATINGS, apply_split, n_cold_users, select_cold_users

    tr = training_ratings(split)
    users = sorted(tr["userid"].unique())
    pseudo = select_cold_users(users, n_cold_users(len(users), fraction), seed)
    pool = np.array(sorted(set(users) - set(pseudo)), dtype=object)
    vs = apply_split(tr, pseudo, pool, split.T)              # semua rating < T: warm_test kosong
    counts = tr.groupby("userid").size()
    enough = {u for u in pseudo if counts[u] >= MIN_RATINGS}
    return vs, tr, enough
