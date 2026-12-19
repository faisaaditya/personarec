"""Tes generator kuis kepribadian (data sintetis)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from personarec import quiz as Q
from personarec.split import apply_split, compute_T, eligible_users
from test_split import make_ratings


def toy():
    # tetangga: a, b, c, d dengan sifat 1-D efektif (sifat pertama berbeda, lainnya sama)
    train = pd.DataFrame({
        "userid":  ["a", "a", "b", "b", "c", "c", "d"],
        "movieId": [1,   2,   1,   3,   2,   3,   4],
        "rating":  [5.0, 4.0, 4.5, 2.0, 4.0, 5.0, 4.0],
    })
    pmap = {u: np.array([v, 1, 2, 3, 4], dtype=float) for u, v in zip("abcde", [1.0, 2.0, 2.0, 7.0, 3.0])}
    pmap = {u: v + np.array([0, 0.1, 0.2, 0.3, 0.4]) * (i % 2) for i, (u, v) in enumerate(pmap.items())}
    return train, pmap


def test_neighbors_distance_then_userid_and_self_excluded():
    train, pmap = toy()
    m = Q.PersonalityKNN(k=2).fit(train, pmap, catalog=range(1, 6))
    nb = [m.users_[i] for i in m.neighbors(pmap["b"], self_id="b")]
    assert "b" not in nb and len(nb) == 2
    # tanpa self_id, b sendiri tetangga terdekat (jarak 0)
    assert m.users_[m.neighbors(pmap["b"])[0]] == "b"
    # seri jarak dipecah userid menaik
    m2 = Q.PersonalityKNN(k=4).fit(train, {u: np.zeros(5) + (u == "d") for u in "abcd"}, catalog=range(1, 6))
    assert [m2.users_[i] for i in m2.neighbors(np.zeros(5))] == ["a", "b", "c", "d"]


def test_scores_count_liked_neighbors_tiebreak_and_fill():
    train, _ = toy()
    flat = {u: np.array([i, 0, 0, 0, 0], dtype=float) for i, u in enumerate("abcd")}
    flat = {u: v + np.array([0, 1, 1, 1, 1]) * 1e-9 * i for i, (u, v) in enumerate(flat.items())}
    m = Q.PersonalityKNN(k=3).fit(train, flat, catalog=range(1, 7))
    # query dekat a: tetangga a, b, c -> suka: a{1,2} b{1} c{2,3}  => 1:2, 2:2, 3:1
    sc = m.scores(flat["a"])
    assert sc.to_dict() == {1: 2, 2: 2, 3: 1}
    recs, n_fill = m.recommend(flat["a"], excluded=frozenset({2}), n=4)
    # 1, 3 dari skor; isi popularity: jumlah rating 1:2,2:2,3:2,4:1 -> 4, lalu 5
    assert recs == [1, 3, 4, 5] and n_fill == 2


def test_placebo_is_permutation_of_whole_vectors_and_seeded():
    pmap = {f"u{i:02d}": np.array([i, i + 0.5, i + 1, i + 1.5, i + 2]) for i in range(30)}
    a, b = Q.placebo_map(pmap, 42), Q.placebo_map(pmap, 42)
    assert all(np.array_equal(a[u], b[u]) for u in pmap)
    assert sorted(tuple(v) for v in a.values()) == sorted(tuple(v) for v in pmap.values())
    assert any(not np.array_equal(a[u], pmap[u]) for u in pmap)
    assert not all(np.array_equal(a[u], Q.placebo_map(pmap, 43)[u]) for u in pmap)


def test_placebo_used_consistently_in_fit_and_inference():
    train, pmap = toy()
    pl = Q.placebo_map(pmap, 7)
    m = Q.PersonalityKNN(k=2).fit(train, pl, catalog=range(1, 6))
    for u in "abcd":
        assert np.array_equal(m.Z_[m.user_pos_[u]], (pl[u] - m.mean_) / m.std_)
    # inferensi: tetangga dihitung dari vektor placebo query terhadap vektor placebo latih
    z = (pl["e"] - m.mean_) / m.std_
    d = np.sqrt(((np.stack([(pl[u] - m.mean_) / m.std_ for u in m.users_]) - z) ** 2).sum(axis=1))
    assert m.neighbors(pl["e"]).tolist() == np.lexsort((np.arange(4), d))[:2].tolist()


def test_no_personality_mode_has_no_quiz_source():
    assert "quiz" not in Q.candidate_sources("none")
    assert "quiz" in Q.candidate_sources("personality") and "quiz" in Q.candidate_sources("placebo")
    with pytest.raises(ValueError):
        Q.candidate_sources("x")


def test_pseudo_cold_reads_training_only_and_pool_excludes_pseudo():
    r = make_ratings(n_users=60)
    users = eligible_users(r)
    T = compute_T(r[r["userid"].isin(set(users[8:]))], 0.8)
    sp = apply_split(r, users[:8], users[8:], T)
    vs, tr, enough = Q.pseudo_cold_split(sp)
    assert (tr["t"] < T).all() and not set(tr["userid"]) & set(users[:8])
    pseudo = set(vs.cold_users)
    assert pseudo and not pseudo & set(vs.warm_train["userid"])
    assert (vs.warm_train["t"] < T).all() and (vs.cold_test["t"] < T).all()
    assert enough <= pseudo
    pmap = dict(zip(users, np.random.default_rng(0).normal(size=(len(users), 5))))
    m = Q.PersonalityKNN(k=5).fit(vs.warm_train, pmap, catalog=set(r["movieId"]))
    assert not pseudo & set(m.users_)
