"""Hybrid: kandidat multi-sumber + ranker LightGBM LambdaRank (keputusan 19 Des 2026, docs/hybrid.md).

Segmen: 'k0' (cold start K = 0), 'k5' (cold start K = 5), 'warm'.
Mode: 'personality' (skor asli), 'placebo' (vektor sifat dipermutasi per seed), 'none'
(tanpa kepribadian: tanpa generator kuis dan tanpa fitur sifat).
Pola ranker mengikuti retail-two-stage-recsys (src/recsys/ranker/lgbm.py).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from personarec.baselines import ItemKNN, Popularity
from personarec.content import ContentRecommender
from personarec.quiz import TRAITS, PersonalityKNN

SOURCES = ("popularity", "itemknn", "content", "quiz")
SEGMENT_SOURCES = {"k0": ("popularity", "quiz"), "k5": SOURCES, "warm": SOURCES}
SEGMENTS = tuple(SEGMENT_SOURCES)
MODES = ("personality", "placebo", "none")
N_PER_SOURCE = 50
SEEDS = (42, 43, 44, 45, 46)
N_FOLDS = 5
KNN_K, CONTENT_N, QUIZ_K = 20, 5, 100
GRID = [{"num_leaves": nl, "min_data_in_leaf": md} for nl in (15, 31, 63) for md in (100, 50, 20)]
LEARNING_RATE, MAX_ROUNDS, EARLY_STOP = 0.05, 1000, 50
MIN_RATINGS_COLD = 15
GENRES = ("Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama",
          "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
          "War", "Western")
FILM_FEATURES = ("film_log_count", "film_mean_rating", "film_year", "film_has_emb") + tuple(f"g_{g}" for g in GENRES)


def segment_sources(segment: str, mode: str) -> tuple:
    if mode not in MODES:
        raise ValueError(mode)
    src = SEGMENT_SOURCES[segment]
    return tuple(s for s in src if s != "quiz") if mode == "none" else src


def features(segment: str, mode: str) -> list:
    cols = [f"{p}_{s}" for s in segment_sources(segment, mode) for p in ("in", "score", "rank")]
    cols += list(FILM_FEATURES) + ["hist_len"]
    if mode != "none":
        cols += [f"trait_{t}" for t in TRAITS]
    return cols


# ---------------------------------------------------------------- kueri dan partisi pengguna

@dataclass
class Query:
    userid: str
    history: list                      # movieId urut waktu (konteks K = 5, riwayat hangat, atau kosong)
    excluded: frozenset                # D18: film lain yang dirating pengguna, di luar target
    targets: dict = field(default_factory=dict)   # movieId -> rating (kosong saat inferensi)


def partition_users(tr: pd.DataFrame, seed: int = 42, fraction: float = 0.2):
    """(R, V): V = pseudo-cold langkah kuis (pemilihan cara split v6), R = sisanya. Urut userid."""
    from personarec.split import n_cold_users, select_cold_users

    users = sorted(tr["userid"].unique())
    V = sorted(select_cold_users(users, n_cold_users(len(users), fraction), seed))
    R = sorted(set(users) - set(V))
    return R, V


def folds(users, seed: int, n_folds: int = N_FOLDS) -> list:
    perm = np.random.default_rng(seed).permutation(np.array(sorted(users), dtype=object))
    return [sorted(f) for f in np.array_split(perm, n_folds)]


def cold_queries(tr: pd.DataFrame, users, segment: str) -> list:
    """Pseudo-cold: target = 5 rating latih terakhir; konteks K = 5 = 5 pertama; minimal 15 rating."""
    out = []
    sub = tr[tr["userid"].isin(set(users))]
    for u, g in sub.groupby("userid", sort=True):               # baris sudah urut (t, movieId)
        if len(g) < MIN_RATINGS_COLD:
            continue
        m = g["movieId"].tolist()
        tgt = g.tail(5)
        targets = dict(zip(tgt["movieId"], tgt["rating"]))
        hist = m[:5] if segment == "k5" else []
        out.append(Query(u, hist, frozenset(m) - frozenset(targets), targets))
    return out


def warm_queries(tr: pd.DataFrame, users, t_val: int) -> list:
    """Hangat temporal: riwayat t < t_val; target = 5 terakhir dalam [t_val, T)."""
    out = []
    sub = tr[tr["userid"].isin(set(users))]
    for u, g in sub.groupby("userid", sort=True):
        hist = g[g["t"] < t_val]
        post = g[g["t"] >= t_val]
        if hist.empty or post.empty:
            continue
        tgt = post.tail(5)
        targets = dict(zip(tgt["movieId"], tgt["rating"]))
        out.append(Query(u, hist["movieId"].tolist(), frozenset(g["movieId"]) - frozenset(targets), targets))
    return out


# ---------------------------------------------------------------- generator kandidat

def _top(ids: np.ndarray, scores: np.ndarray, excluded, n: int):
    order = np.lexsort((ids, -scores))
    out_i, out_s = [], []
    for i in order:
        m = int(ids[i])
        if m not in excluded:
            out_i.append(m)
            out_s.append(float(scores[i]))
            if len(out_i) == n:
                break
    return out_i, out_s


class Generators:
    """Keempat generator dan fitur film, di-fit pada satu data fit (``pool``)."""

    def __init__(self, emb, emb_ids, movies: pd.DataFrame):
        self.emb_ids = np.asarray(emb_ids)
        self.movies = movies
        # embedding tetap (tidak di-fit pada rating); hanya profil dan skor yang dipakai
        self.content = ContentRecommender(emb, self.emb_ids, n_history=CONTENT_N)

    def fit(self, pool: pd.DataFrame, catalog, pmaps: dict) -> "Generators":
        """``pmaps``: mode ('personality'/'placebo') -> peta userid -> vektor sifat."""
        self.pop = Popularity().fit(pool, catalog)
        self.knn = ItemKNN(max_k=KNN_K).fit(pool, catalog).set_k(KNN_K)
        self.quiz = {m: PersonalityKNN(QUIZ_K).fit(pool, pm, catalog) for m, pm in pmaps.items()}
        self.pmaps = pmaps
        st = pool.groupby("movieId")["rating"].agg(["size", "mean"])
        f = pd.DataFrame(index=pd.Index(sorted(catalog), name="movieId"))
        f["film_log_count"] = np.log1p(st["size"].reindex(f.index).fillna(0.0))
        f["film_mean_rating"] = st["mean"].reindex(f.index)
        mv = self.movies.set_index("movieId")
        f["film_year"] = (mv["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)).reindex(f.index)
        f["film_has_emb"] = f.index.isin(self.emb_ids).astype(float)
        gen = mv["genres"].reindex(f.index).fillna("").str.split("|")
        for g in GENRES:
            f[f"g_{g}"] = gen.map(lambda x, g=g: float(g in x))
        self.film_ = f
        return self

    def set_placebo(self, pool: pd.DataFrame, catalog, pmap: dict) -> "Generators":
        """Ganti peta dan model kuis placebo (seed lain) tanpa fit ulang generator lain."""
        self.quiz["placebo"] = PersonalityKNN(QUIZ_K).fit(pool, pmap, catalog)
        self.pmaps = {**self.pmaps, "placebo": pmap}
        return self

    def base_lists(self, q: Query, segment: str) -> dict:
        ex = q.excluded
        out = {}
        r = self.pop.ranking_
        sc = self.pop.score_.reindex(r).to_numpy(dtype=float)
        out["popularity"] = _top(r, sc, ex, N_PER_SOURCE)
        if segment != "k0":
            s = self.knn.scores(q.history)
            out["itemknn"] = _top(s.index.to_numpy(), s.to_numpy(), ex, N_PER_SOURCE)
            p = self.content.profile(q.history)
            if p is None:
                out["content"] = ([], [])
            else:
                cs = np.einsum("ij,j->i", self.content.emb_, p)
                out["content"] = _top(self.content.ids_, cs, ex, N_PER_SOURCE)
        return out

    def quiz_list(self, q: Query, mode: str, segment: str):
        model = self.quiz[mode]
        s = model.scores(self.pmaps[mode][q.userid], self_id=q.userid if segment == "warm" else None)
        return _top(s.index.to_numpy(), s.to_numpy(), q.excluded, N_PER_SOURCE)

    def traits_z(self, userid, mode: str) -> np.ndarray:
        m = self.quiz[mode]
        return (self.pmaps[mode][userid] - m.mean_) / m.std_


def assemble(q: Query, lists: dict, segment: str, gens: Generators, mode: str) -> pd.DataFrame:
    """Baris kandidat (gabungan sumber) dengan fitur dan label (rating x 2 untuk target)."""
    srcs = segment_sources(segment, mode)
    cand = sorted({m for s in srcs for m in lists[s][0]})
    df = pd.DataFrame({"userid": q.userid, "movieId": np.array(cand, dtype=np.int64)})
    for s in srcs:
        ids, sc = lists[s]
        pos = {m: i for i, m in enumerate(ids)}
        df[f"in_{s}"] = [float(m in pos) for m in cand]
        df[f"score_{s}"] = [sc[pos[m]] if m in pos else np.nan for m in cand]
        df[f"rank_{s}"] = [pos[m] + 1.0 if m in pos else np.nan for m in cand]
    film = gens.film_.reindex(df["movieId"]).to_numpy()
    df[list(FILM_FEATURES)] = film
    df["hist_len"] = float(len(q.history))
    if mode != "none":
        z = gens.traits_z(q.userid, mode)
        for t, v in zip(TRAITS, z):
            df[f"trait_{t}"] = v
    df["label"] = [int(round(q.targets.get(m, 0.0) * 2)) for m in cand]
    return df


def compact(df: pd.DataFrame) -> pd.DataFrame:
    """Fitur float32 dan label int8 (hemat memori). Dipakai sama di validasi, model akhir, dan uji,
    sehingga nilai fitur yang dilihat ranker identik di semua tahap."""
    out = df.copy()
    fcols = [c for c in out.columns if c not in ("userid", "movieId", "label")]
    out[fcols] = out[fcols].astype(np.float32)
    out["label"] = out["label"].astype(np.int8)
    return out


def build_groups(gens: Generators, queries: list, segment: str, modes, cache: dict | None = None) -> dict:
    """mode -> DataFrame semua grup (urut userid, lalu movieId). Mode 'none' memakai daftar
    sumber non-kuis yang sama. ``cache``: daftar sumber non-kuis per userid untuk data fit yang sama."""
    frames = {m: [] for m in modes}
    for q in queries:
        if cache is not None and q.userid in cache:
            base = cache[q.userid]
        else:
            base = gens.base_lists(q, segment)
            if cache is not None:
                cache[q.userid] = base
        for mode in modes:
            lists = dict(base)
            if mode != "none":
                lists["quiz"] = gens.quiz_list(q, mode, segment)
            frames[mode].append(assemble(q, lists, segment, gens, mode))
    return {m: (compact(pd.concat(f, ignore_index=True)) if f else pd.DataFrame()) for m, f in frames.items()}


# ---------------------------------------------------------------- ranker

def params(num_leaves: int, min_data_in_leaf: int, seed: int) -> dict:
    return {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10],
        "label_gain": [i / 2 for i in range(11)],              # label = rating x 2 -> gain = rating
        "learning_rate": LEARNING_RATE, "num_leaves": num_leaves, "min_data_in_leaf": min_data_in_leaf,
        "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8,
        "seed": seed, "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbose": -1,
    }


def with_positive(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.groupby("userid", sort=False)["label"].transform("max") > 0]


def to_dataset(frame: pd.DataFrame, cols: list, reference=None):
    import lightgbm as lgb

    sizes = frame.groupby("userid", sort=False).size().to_numpy()
    return lgb.Dataset(frame[cols].to_numpy(dtype=np.float64), frame["label"].to_numpy(),
                       group=sizes, feature_name=cols, reference=reference, free_raw_data=False)


def train_ranker(train: pd.DataFrame, cols: list, prm: dict, rounds: int, valid: pd.DataFrame | None = None):
    import lightgbm as lgb

    tr = to_dataset(with_positive(train), cols)
    kw = {}
    if valid is not None:
        kw["valid_sets"] = [to_dataset(with_positive(valid), cols, reference=tr)]
        kw["callbacks"] = [lgb.early_stopping(EARLY_STOP, verbose=False)]
    return lgb.train(prm, tr, num_boost_round=rounds, **kw)


def rank(frame: pd.DataFrame, booster, cols: list, k: int = 10) -> dict:
    """userid -> top-k movieId (skor menurun, lalu movieId menaik)."""
    f = frame[["userid", "movieId"]].copy()
    f["s"] = booster.predict(frame[cols].to_numpy(dtype=np.float64))
    f = f.sort_values(["userid", "s", "movieId"], ascending=[True, False, True], kind="mergesort")
    return {u: g["movieId"].head(k).astype(int).tolist() for u, g in f.groupby("userid", sort=False)}


# ---------------------------------------------------------------- pembekuan

def sha256_path(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_frozen(manifest_path, repo_root, check_git: bool = True) -> dict:
    """Pengaman uji: file beku harus ada, ter-commit, working tree bersih, dan semua hash cocok."""
    manifest_path, repo_root = Path(manifest_path), Path(repo_root)
    if not manifest_path.exists():
        raise RuntimeError("file beku tidak ada; uji tidak boleh dijalankan")
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    if check_git:
        rel = str(manifest_path.resolve().relative_to(repo_root.resolve()))
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=repo_root,
                                 capture_output=True).returncode == 0
        if not tracked:
            raise RuntimeError("file beku belum di-commit")
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            raise RuntimeError("working tree tidak bersih")
    for rel, h in man["artifact_sha256"].items():
        p = repo_root / rel
        if not p.exists() or sha256_path(p) != h:
            raise RuntimeError(f"hash artefak tidak cocok: {rel}")
    return man


def plan_fits(tr: pd.DataFrame, R, V, seed: int, t_val: int, stage: str) -> list:
    """Daftar (nama, data fit, {segmen: kueri}) untuk satu tahap (docs/hybrid.md, butir 4 dan 8).

    stage 'train': grup latih dari R (cold: 5 fold di R; hangat: R dengan t < t_val).
    stage 'valid': grup validasi V (cold: fit pada R; hangat: fit pada semua t < t_val).
    stage 'final': grup latih dari R ∪ V (cold: 5 fold; hangat: semua t < t_val).
    ``tr`` harus ``training_ratings(split)``: tidak ada rating >= T atau pengguna cold start.
    """
    plans = []
    if stage in ("train", "final"):
        users = list(R) if stage == "train" else sorted(set(R) | set(V))
        for i, f in enumerate(folds(users, seed)):
            pool = tr[tr["userid"].isin(set(users) - set(f))]
            plans.append((f"cold_fold{i}", pool, {s: cold_queries(tr, f, s) for s in ("k0", "k5")}))
        wpool = tr[tr["userid"].isin(set(users)) & (tr["t"] < t_val)]
        plans.append(("warm", wpool, {"warm": warm_queries(tr, users, t_val)}))
    elif stage == "valid":
        pool = tr[tr["userid"].isin(set(R))]
        plans.append(("cold_valid", pool, {s: cold_queries(tr, V, s) for s in ("k0", "k5")}))
        wpool = tr[tr["t"] < t_val]
        plans.append(("warm_valid", wpool, {"warm": warm_queries(tr, V, t_val)}))
    else:
        raise ValueError(stage)
    return plans
