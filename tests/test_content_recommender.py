"""Tes kandidat konten (ContentRecommender) dengan embedding sintetis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from personarec.content import ContentRecommender
from personarec.evaluation import build_eval_sets, evaluate, history_from, validation_split
from personarec.split import apply_split, compute_T, eligible_users
from test_split import make_ratings


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def toy():
    # film 1..5 ber-embedding (2 dimensi); film 6 tanpa embedding
    ids = np.array([5, 1, 2, 3, 4])                       # sengaja tidak urut
    emb = np.stack([unit([0, 1]), unit([1, 0]), unit([1, 1]), unit([1, 0]), unit([-1, 0])])
    train = pd.DataFrame({"userid": list("aaabbc"), "movieId": [6, 6, 6, 5, 5, 4]})
    return ContentRecommender(emb.astype(np.float32), ids).fit(train, catalog=range(1, 8))


def test_profile_mean_of_last_n_embedded_then_l2():
    m = toy()
    # riwayat lama -> baru: 5, 6 (tanpa embedding, dilewati), 1
    assert m.profile([5, 6, 1]) == pytest.approx(unit([1, 1]))
    m.set_n_history(1)
    assert m.profile([5, 6, 1]) == pytest.approx(unit([1, 0]))       # 1 film terakhir ber-embedding
    m.set_n_history(2)
    assert m.profile([5, 1, 6]) == pytest.approx(unit([1, 1]))       # 6 dilewati, bukan dihitung
    assert m.profile([6, 999]) is None


def test_scores_cosine_tiebreak_movieid_and_never_unembedded():
    m = toy()
    # profil (1,0): skor 1 = 3 = 1, 2 = 0,707, 5 = 0, 4 = -1; seri 1 dan 3 -> movieId menaik
    recs, n_fill = m.recommend([1], excluded=frozenset(), n=5)
    assert recs == [1, 3, 2, 5, 4] and n_fill == 0
    recs, n_fill = m.recommend([1], excluded=frozenset({1}), n=6)
    # 5 film ber-embedding habis (1 dikecualikan) -> diisi popularity: urutan 6 (3), 5 (2), 4 (1), 1.. -> 6
    assert recs == [3, 2, 5, 4, 6, 7] and n_fill == 2


def test_no_profile_filled_entirely_by_popularity():
    m = toy()
    recs, n_fill = m.recommend([6], excluded=frozenset({6}), n=3)
    assert recs == [5, 4, 1] and n_fill == 3


def test_ids_must_be_in_catalog_and_unique():
    emb = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError):
        ContentRecommender(emb, [1, 1])
    with pytest.raises(ValueError):
        ContentRecommender(emb, [1, 2]).fit(pd.DataFrame({"userid": ["a"], "movieId": [1]}), catalog=[1])


def test_matches_bruteforce_on_synthetic_split():
    r = make_ratings()
    users = eligible_users(r)
    sp = apply_split(r, users[:5], users[5:], compute_T(r[r["userid"].isin(set(users[5:]))], 0.8))
    items = np.array(sorted(r["movieId"].unique()))[::2]             # separuh film ber-embedding
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(len(items), 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    m = ContentRecommender(emb, items, n_history=3).fit(sp.warm_train, set(r["movieId"]))
    es = build_eval_sets(sp, r)["warm"]
    hist = history_from(sp.warm_train)
    n_noprofile = 0
    for u in es.eligible_users("all"):
        recs, n_fill = m.recommend(hist[u], es.excluded[u], 10)
        h = [x for x in hist[u] if x in set(items)][-3:]
        if not h:
            n_noprofile += 1
            assert n_fill == 10
            continue
        p = emb[np.searchsorted(items, h)].mean(axis=0)
        p /= np.linalg.norm(p)
        df = pd.DataFrame({"m": items, "s": emb @ p})
        df = df[~df["m"].isin(es.excluded[u])].sort_values(["s", "m"], ascending=[False, True])
        assert recs[: min(10, len(df))] == df["m"].head(10).tolist()
    assert n_noprofile < len(es.eligible_users("all"))


def test_validation_does_not_read_ratings_at_or_after_T():
    r = make_ratings()
    users = eligible_users(r)
    T = compute_T(r[r["userid"].isin(set(users[5:]))], 0.8)
    sp = apply_split(r, users[:5], users[5:], T)
    vs, tr = validation_split(sp)
    assert (tr["t"] < T).all() and not set(tr["userid"]) & set(users[:5])
    items = np.array(sorted(r["movieId"].unique()))
    emb = np.random.default_rng(2).normal(size=(len(items), 4))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    m = ContentRecommender(emb, items).fit(vs.warm_train, set(r["movieId"]))
    es = build_eval_sets(vs, tr)["warm"]
    hv = history_from(vs.warm_train)
    assert all(max(r.loc[r["movieId"].isin(h) & (r["userid"] == u), "t"]) < vs.T for u, h in hv.items())
    per_user, _ = evaluate(lambda u, ex, k: m.recommend(hv.get(u, []), ex, k)[0], es, "all")
    assert len(per_user) == len(es.eligible_users("all"))


def test_identical_vectors_get_identical_scores_and_tie_by_movieid():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(7, 384))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    emb = base[rng.integers(0, 7, size=3000)]                  # banyak baris identik di posisi acak
    ids = rng.permutation(np.arange(10_000, 13_000))
    m = ContentRecommender(emb.astype(np.float32), ids).fit(
        pd.DataFrame({"userid": ["a"], "movieId": [10_000]}), catalog=ids)
    q = int(ids[0])
    recs, _ = m.recommend([q], excluded=frozenset(), n=50)
    s = np.einsum("ij,j->i", m.emb_, m.profile([q]))
    top = np.flatnonzero(s == s.max())
    assert recs[: min(50, len(top))] == sorted(m.ids_[top].tolist())[:50]
