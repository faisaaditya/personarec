"""Tes AC1 (data sintetis)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from personarec import ac1 as A
from personarec.metrics import bootstrap_indices
from personarec.split import apply_split, compute_T, eligible_users
from test_split import make_ratings


def test_ranks_match_pandas():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, size=(7, 30)).astype(float)
    exp = pd.DataFrame(a.T).rank(method="average").to_numpy().T
    assert np.allclose(A.avg_rank_rows(a), exp)
    codes, k = A._codes(a[0])
    assert np.allclose(A._rank_codes(codes[None], k)[0], exp[0])


def test_r2_matches_lstsq_and_holm_by_hand():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(50, 3)), rng.normal(size=(50, 2))
    A1 = np.column_stack([np.ones(50), X])
    for j in range(2):
        res = Y[:, j] - A1 @ np.linalg.lstsq(A1, Y[:, j], rcond=None)[0]
        r2 = 1 - (res ** 2).sum() / ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
        assert A.r2_stack(X[None], Y)[0, j] == pytest.approx(r2)
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_user_measures_hand_computed():
    movies = pd.DataFrame({"movieId": [1, 2, 3, 4], "genres": ["Drama|Comedy", "Drama", "IMAX", "(no genres listed)"]})
    gm = A.genre_matrix(movies)
    assert list(gm.index) == [1, 2]                              # 3 (hanya IMAX) dan 4 dibuang
    train = pd.DataFrame({"userid": ["a"] * 4, "movieId": [1, 2, 3, 99], "rating": [5.0, 3.0, 1.0, 1.0]})
    users, share, dev, n = A.user_measures(train, gm, min_films=2)
    d, c = A.GENRES.index("Drama"), A.GENRES.index("Comedy")
    assert n[0] == 2 and share[0, d] == 1.0 and share[0, c] == 0.5
    # rata-rata pengguna dari film terpakai saja: (5+3)/2 = 4 -> deviasi Drama (1 + -1)/2 = 0
    assert dev[0, d] == 0.0 and np.isnan(dev[0, c])             # Comedy hanya 1 film < 2


def sp(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())        # Spearman tanpa scipy


def test_spearman_matches_pandas_and_masked_bootstrap_matches_loop():
    rng = np.random.default_rng(2)
    X = rng.integers(2, 15, size=(60, 2)) / 2
    Y = np.column_stack([rng.normal(size=60), np.where(rng.random(60) < 0.3, np.nan, rng.normal(size=60))])
    perms = A.permutations(60, 50, seed=42)
    bi = bootstrap_indices(60, 20, 42)
    out = A.spearman_cells(X, Y, perms, bi)
    for r in out.itertuples():
        m = ~np.isnan(Y[:, r.col])
        exp = sp(X[m, r.trait], Y[m, r.col])
        assert r.rho == pytest.approx(exp)
    # bootstrap terserial untuk satu sel bermask
    m = ~np.isnan(Y[:, 1])
    vals = [sp(X[row[m[row]], 0], Y[row[m[row]], 1]) for row in bi]
    r = out[(out.col == 1) & (out.trait == 0)].iloc[0]
    assert r.ci_low == pytest.approx(np.nanquantile(vals, 0.025))
    assert r.ci_high == pytest.approx(np.nanquantile(vals, 0.975))


def test_omnibus_detects_planted_signal_not_noise():
    rng = np.random.default_rng(3)
    n = 400
    X = rng.integers(2, 15, size=(n, 5)) / 2
    noise = rng.normal(size=(n, 4))
    perms = A.permutations(n, 500, seed=42)
    res0 = A.omnibus(X, noise, perms)
    Y = noise.copy()
    Y[:, 0] += 0.5 * (X[:, 0] - X[:, 0].mean())
    Y[:, 1] = np.where(rng.random(n) < 0.3, np.nan, Y[:, 1] - 0.4 * X[:, 4])   # kolom bermask
    res1 = A.omnibus(X, Y, perms)
    assert res1["p"] < 0.01 and res1["effect_excess_r2"] > 0
    assert res0["p"] > 0.05
    assert res1["n_per_column"][1] < n and res1["n_per_column"][0] == n


def test_analysis_reads_training_data_only():
    r = make_ratings()
    users = eligible_users(r)
    sp = apply_split(r, users[:5], users[5:], compute_T(r[r["userid"].isin(set(users[5:]))], 0.8))
    movies = pd.DataFrame({"movieId": sorted(r["movieId"].unique())})
    movies["genres"] = np.where(movies["movieId"] % 2 == 0, "Drama", "Comedy|Horror")
    pers = pd.DataFrame({"userid": users, **{t: np.arange(len(users)) % 7 + 1.0 for t in A.TRAITS}})
    a = A.analysis_data(sp, movies, pers)
    # rating >= T dan rating cold start diubah sembarang: hasil tidak boleh berubah
    r2 = r.copy()
    leak = (r2["t"] >= sp.T) | r2["userid"].isin(set(users[:5]))
    r2.loc[leak, "rating"] = 0.5
    r2.loc[leak, "movieId"] = r2.loc[leak, "movieId"].max()
    sp2 = apply_split(r2, users[:5], users[5:], sp.T)
    assert not sp2.cold_test.equals(sp.cold_test)               # data di luar latih memang berubah
    b = A.analysis_data(sp2, movies, pers)
    assert set(a["users"]) <= set(users[5:])
    assert np.array_equal(a["share"], b["share"]) and np.array_equal(a["X"], b["X"])
    assert np.allclose(np.nan_to_num(a["dev"]), np.nan_to_num(b["dev"]))
