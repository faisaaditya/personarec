"""AC1: uji hipotesis kepribadian vs selera film (keputusan 19 Des 2026, docs/ac1.md).

Hanya membaca rating yang diberikan (panggil dengan ``evaluation.training_ratings``),
metadata genre ``movies.csv`` 32M, dan lima skor kepribadian. numpy dan pandas saja.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRAITS = ("openness", "agreeableness", "emotional_stability", "conscientiousness", "extraversion")
GENRES = ("Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama",
          "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
          "War", "Western")                                   # 18 genre; tanpa IMAX dan (no genres listed)
MIN_FILMS_DEV = 5
N_PERM = 10_000
PERM_SEED = 42


def genre_matrix(movies: pd.DataFrame) -> pd.DataFrame:
    """movieId x 18 genre (bool); hanya film dengan minimal satu dari 18 genre."""
    g = movies.set_index("movieId")["genres"].astype(str).str.split("|")
    m = pd.DataFrame({k: g.map(lambda x, k=k: k in x) for k in GENRES})
    return m.loc[m.any(axis=1)]


def user_measures(train: pd.DataFrame, gm: pd.DataFrame, min_films: int = MIN_FILMS_DEV):
    """(userid urut, porsi genre [n x 18], deviasi rating [n x 18, NaN jika < min_films], jumlah film).

    Film yang dipakai: film latih yang ada di ``gm``. Rata-rata pengguna dihitung dari film itu."""
    r = train.loc[train["movieId"].isin(gm.index), ["userid", "movieId", "rating"]]
    r = r.assign(dev=r["rating"] - r.groupby("userid")["rating"].transform("mean"))
    G = gm.loc[r["movieId"]].to_numpy(dtype=np.float64)          # baris rating x genre
    users, ui = np.unique(r["userid"].to_numpy(dtype=object), return_inverse=True)
    n_u, n_g = len(users), len(GENRES)
    cnt = np.zeros((n_u, n_g))
    dev = np.zeros((n_u, n_g))
    np.add.at(cnt, ui, G)
    np.add.at(dev, ui, G * r["dev"].to_numpy()[:, None])
    n_films = np.bincount(ui, minlength=n_u).astype(np.float64)
    share = cnt / n_films[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = np.where(cnt >= min_films, dev / cnt, np.nan)
    return users, share, dev, n_films


def zscore(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=0)) / X.std(axis=0)


def r2_stack(Xs: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """R² OLS (intersep + kolom X) untuk tumpukan X (B, n, p) dan Y (n, q). Hasil (B, q)."""
    B, n, _ = Xs.shape
    A = np.concatenate([np.ones((B, n, 1)), Xs], axis=2)
    Q, _ = np.linalg.qr(A)
    Yc = Y - Y.mean(axis=0)
    proj = np.einsum("bnp,nq->bpq", Q, Yc)
    return (proj ** 2).sum(axis=1) / (Yc ** 2).sum(axis=0)


def avg_rank_rows(a: np.ndarray) -> np.ndarray:
    """Peringkat rata-rata (1..n, seri dirata-rata) per baris array 2D."""
    B, n = a.shape
    order = np.argsort(a, axis=1, kind="stable")
    s = np.take_along_axis(a, order, axis=1)
    new = np.ones((B, n), dtype=bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    gid = np.cumsum(new, axis=1) - 1 + (np.arange(B) * n)[:, None]
    pos = np.broadcast_to(np.arange(1, n + 1, dtype=np.float64), (B, n))
    with np.errstate(invalid="ignore", divide="ignore"):         # slot grup kosong tidak dipakai
        avg = np.bincount(gid.ravel(), weights=pos.ravel()) / np.bincount(gid.ravel())
    out = np.empty((B, n))
    np.put_along_axis(out, order, avg[gid], axis=1)
    return out


def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Korelasi Pearson per baris antara a (B, n) dan b (B, n) atau (n,)."""
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    return (a * b).sum(axis=-1) / np.sqrt((a ** 2).sum(axis=-1) * (b ** 2).sum(axis=-1))


def _corr_rows_masked(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Korelasi Pearson per baris hanya atas elemen dengan w = True."""
    w = w.astype(np.float64)
    n = w.sum(axis=1, keepdims=True)
    a = np.where(w > 0, a, 0.0)
    b = np.where(w > 0, b, 0.0)
    am = (a * w).sum(axis=1, keepdims=True) / n
    bm = (b * w).sum(axis=1, keepdims=True) / n
    da, db = (a - am) * w, (b - bm) * w
    with np.errstate(invalid="ignore", divide="ignore"):
        return (da * db).sum(axis=1) / np.sqrt((da ** 2).sum(axis=1) * (db ** 2).sum(axis=1))


def permutations(n: int, n_perm: int = N_PERM, seed: int = PERM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n) for _ in range(n_perm)])


def omnibus(X: np.ndarray, Y: np.ndarray, perms: np.ndarray, chunk: int = 250) -> dict:
    """Uji permutasi: statistik = rata-rata R² atas kolom Y (sel NaN = pengguna tidak ikut di kolom itu).

    Baris X dipermutasi; kekosongan sel melekat pada pengguna (tidak dipermutasi)."""
    Z = zscore(X)
    q = Y.shape[1]
    masks = [~np.isnan(Y[:, j]) for j in range(q)]
    if min(m.sum() for m in masks) <= Z.shape[1] + 1:
        raise ValueError("terlalu sedikit pengguna di salah satu kolom untuk OLS")
    full = all(m.all() for m in masks)

    def stat(Zs):                                              # Zs (B, n, p) -> (B, q)
        if full:
            return r2_stack(Zs, Y)
        return np.stack([r2_stack(Zs[:, m], Y[m, j:j + 1])[:, 0] for j, m in enumerate(masks)], axis=1)

    obs_cols = stat(Z[None])[0]
    null = np.concatenate([stat(Z[perms[s:s + chunk]]).mean(axis=1) for s in range(0, len(perms), chunk)])
    obs = float(obs_cols.mean())
    return {
        "stat_mean_r2": obs,
        "r2_per_column": obs_cols.tolist(),
        "n_per_column": [int(m.sum()) for m in masks],
        "null_mean": float(null.mean()),
        "null_q95": float(np.quantile(null, 0.95)),
        "null_q975": float(np.quantile(null, 0.975)),
        "effect_excess_r2": obs - float(null.mean()),
        "min_detectable_excess_r2": float(np.quantile(null, 0.975)) - float(null.mean()),
        "p": float((1 + (null >= obs).sum()) / (1 + len(null))),
        "n_perm": int(len(perms)),
    }


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def _codes(x: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(x, return_inverse=True)
    return inv.ravel(), int(inv.max() + 1)


def _rank_codes(codes: np.ndarray, k: int) -> np.ndarray:
    """Peringkat rata-rata untuk nilai diskret (kode 0..k-1), per baris (B, n). O(n), tanpa sort."""
    B, n = codes.shape
    off = codes + (np.arange(B) * k)[:, None]
    cnt = np.bincount(off.ravel(), minlength=B * k).reshape(B, k).astype(np.float64)
    before = np.cumsum(cnt, axis=1) - cnt
    table = before + (cnt + 1) / 2
    return np.take_along_axis(table, codes, axis=1)


def spearman_cells(X: np.ndarray, Y: np.ndarray, perms: np.ndarray, boot_idx: np.ndarray,
                   chunk: int = 500) -> pd.DataFrame:
    """Spearman per sifat x kolom Y: rho, interval bootstrap persentil 95%, p permutasi dua arah."""
    rows = []
    for j in range(Y.shape[1]):
        m = ~np.isnan(Y[:, j])
        idx_m = np.flatnonzero(m)
        y = Y[m, j]
        ry = avg_rank_rows(y[None])[0]
        for t in range(X.shape[1]):
            codes_all, k = _codes(X[:, t])
            rho = float(_corr_rows(_rank_codes(codes_all[idx_m][None], k), ry)[0])
            null = np.concatenate([
                np.abs(_corr_rows(_rank_codes(codes_all[perms[s:s + chunk]][:, idx_m], k), ry))
                for s in range(0, len(perms), chunk)])
            boot = []
            for s in range(0, len(boot_idx), chunk):
                bi = boot_idx[s:s + chunk]
                keep = m[bi]                                   # pengguna resample yang selnya terisi
                # sel kosong diberi nilai terbesar: peringkat sel terisi tidak terpengaruh
                yb = np.where(keep, Y[bi, j], np.inf)
                cb = np.where(keep, codes_all[bi], k)
                boot.append(_corr_rows_masked(_rank_codes(cb, k + 1), avg_rank_rows(yb), keep))
            boot = np.concatenate(boot)
            rows.append({"col": j, "trait": t, "n": int(m.sum()), "rho": rho,
                         "ci_low": float(np.nanquantile(boot, 0.025)),
                         "ci_high": float(np.nanquantile(boot, 0.975)),
                         "p_perm": float((1 + (null >= abs(rho)).sum()) / (1 + len(null)))})
    return pd.DataFrame(rows)


def analysis_data(split, movies: pd.DataFrame, personality: pd.DataFrame) -> dict:
    """Data AC1 dari data latih saja (``training_ratings``): pengguna, sifat, porsi, deviasi."""
    from personarec.evaluation import training_ratings

    train = training_ratings(split)
    gm = genre_matrix(movies)
    users, share, dev, n_films = user_measures(train, gm)
    p = personality.set_index("userid").loc[list(users), list(TRAITS)]
    if p.isna().any().any():
        raise ValueError("ada pengguna analisis tanpa skor kepribadian")
    return {"users": users, "X": p.to_numpy(dtype=np.float64), "share": share, "dev": dev,
            "n_films": n_films, "n_train_rows": int(len(train)),
            "n_rows_used": int(train["movieId"].isin(gm.index).sum())}
