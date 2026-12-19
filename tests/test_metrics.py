"""Tes rumus metrik, bootstrap, dan baseline popularity (data sintetis, nilai dihitung tangan)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import personarec.data as D
from personarec import metrics as M
from personarec import split as S
from personarec.baselines import Popularity
from personarec.evaluation import build_eval_sets, evaluate, training_ratings, user_test_dict
from test_dedup import with_twins
from test_split import make_ratings

L2 = math.log2


# --------------------------------------------------------------- NDCG
def test_ndcg_gain_is_rating_for_all_test_items():
    test = {1: 5.0, 2: 2.0, 3: 4.0}
    recs = [9, 2, 1]                     # posisi 2: rating 2 (ikut beri gain), posisi 3: rating 5
    dcg = 2.0 / L2(3) + 5.0 / L2(4)
    idcg = 5.0 / L2(2) + 4.0 / L2(3) + 2.0 / L2(4)
    assert M.ndcg_at_k(recs, test, 10) == pytest.approx(dcg / idcg)


def test_ndcg_perfect_and_zero():
    test = {1: 5.0, 2: 4.0, 3: 1.0}
    assert M.ndcg_at_k([1, 2, 3], test, 10) == pytest.approx(1.0)
    assert M.ndcg_at_k([7, 8, 9], test, 10) == 0.0


def test_ndcg_cutoff_uses_ideal_cut_at_k():
    test = {1: 5.0, 2: 4.0, 3: 3.0, 4: 2.0}
    assert M.ndcg_at_k([1, 2, 99], test, 2) == pytest.approx(1.0)
    assert M.ndcg_at_k([99, 1], test, 1) == 0.0
    assert M.ndcg_at_k([2, 1], test, 2) == pytest.approx((4 / L2(2) + 5 / L2(3)) / (5 / L2(2) + 4 / L2(3)))


# ------------------------------------------------------ metrik sekunder
def test_recall_hr_use_relevance_threshold():
    test = {1: 4.0, 2: 3.5, 3: 5.0, 4: 4.5}       # relevan: 1, 3, 4
    recs = [2, 1, 9]
    assert M.recall_at_k(recs, test, 10) == pytest.approx(1 / 3)
    assert M.hr_at_k(recs, test, 10) == 1.0
    assert M.hr_at_k(recs, test, 1) == 0.0       # film 2 bernilai 3,5: tidak relevan
    assert M.recall_at_k([2], test, 10) == 0.0


def test_map_divides_by_min_relevant_k():
    test = {1: 5.0, 2: 4.0, 3: 1.0}               # relevan: 1, 2
    recs = [9, 1, 8, 2]
    assert M.ap_at_k(recs, test, 10) == pytest.approx((1 / 2 + 2 / 4) / 2)
    many = {i: 5.0 for i in range(20)}            # 20 relevan -> pembagi 10
    assert M.ap_at_k(list(range(10)), many, 10) == pytest.approx(1.0)
    assert M.ap_at_k([99], {1: 2.0}, 10) == 0.0


# ------------------------------------------------------------ bootstrap
def test_bootstrap_deterministic_and_contains_mean():
    v = np.random.default_rng(0).random(200)
    a, b = M.bootstrap_ci(v), M.bootstrap_ci(v)
    assert a == b
    assert a["ci_low"] < a["mean"] < a["ci_high"]
    assert a["mean"] == pytest.approx(v.mean())
    assert M.bootstrap_indices(5).shape == (M.N_BOOTSTRAP, 5)


def test_bootstrap_constant_values_zero_width():
    r = M.bootstrap_ci(np.full(50, 0.3))
    assert r["ci_low"] == pytest.approx(0.3) and r["ci_high"] == pytest.approx(0.3)


def test_paired_bootstrap_uses_same_resample():
    rng = np.random.default_rng(1)
    base = rng.random(300)
    a, b = base + 0.01, base                     # selisih konstan: interval berpasangan nol lebar
    d = M.paired_bootstrap_diff(a, b)
    assert d["mean"] == pytest.approx(0.01)
    assert d["ci_high"] - d["ci_low"] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        M.paired_bootstrap_diff(a, b[:-1])


# ------------------------------------------------------------ popularity
def test_popularity_counts_and_tiebreak():
    train = pd.DataFrame({"userid": list("aabbc"), "movieId": [5, 3, 5, 3, 7]})
    pop = Popularity().fit(train, catalog=[1, 3, 5, 7, 9])
    assert pop.ranking_.tolist() == [3, 5, 7, 1, 9]  # 3 dan 5 seri (2): movieId menaik; 1 dan 9 bernilai 0
    assert pop.recommend(frozenset({3}), k=3) == [5, 7, 1]


def test_popularity_rejects_items_outside_catalog():
    with pytest.raises(ValueError):
        Popularity().fit(pd.DataFrame({"userid": ["a"], "movieId": [4]}), catalog=[1])


@pytest.fixture(scope="module")
def pipeline():
    raw = with_twins(make_ratings(), n_copies=1, pos=5)
    frozen = S.build_split(raw)
    ded = D.dedup_ratings(raw)
    sp = S.apply_split(ded, frozen.cold_users, frozen.warm_users, frozen.T)
    sets = build_eval_sets(sp, ded)
    catalog = set(ded["movieId"])
    pop = Popularity().fit(training_ratings(sp), catalog)
    return sp, ded, sets, catalog, pop


def test_popularity_ignores_test_and_cold_ratings(pipeline):
    """Kebocoran waktu: mengubah rating >= T atau rating cold start tidak mengubah skor."""
    sp, ded, _, catalog, pop = pipeline
    leak = pd.concat([sp.warm_test, sp.cold_test, sp.cold_context] * 50)
    sp_leak = S.Split(**{**sp.__dict__, "warm_test": leak})
    pop2 = Popularity().fit(training_ratings(sp_leak), catalog)
    assert pop2.ranking_.tolist() == pop.ranking_.tolist()
    expected = sp.warm_train.groupby("movieId").size()
    assert (pop.score_.loc[expected.index] == expected).all()


def test_evaluate_respects_exclusion_and_versions(pipeline):
    _, _, sets, _, pop = pipeline
    rec = lambda u, ex, k: pop.recommend(ex, k)
    for name, es in sets.items():
        for version in ("all", "seen"):
            per_user, recs = evaluate(rec, es, version)
            assert per_user["userid"].tolist() == es.eligible_users(version)
            for u, r in recs.items():
                assert len(r) == 10 and not set(r) & es.excluded[u]
            tests = user_test_dict(es, version)
            if version == "seen":
                assert all(set(t) <= es.seen_items for t in tests.values())
            row = per_user.iloc[0]
            u = row["userid"]
            assert row["NDCG@10"] == pytest.approx(M.ndcg_at_k(recs[u], tests[u], 10))
            assert ((per_user.drop(columns="userid") >= 0) & (per_user.drop(columns="userid") <= 1)).all().all()


def test_evaluate_rejects_excluded_recommendation(pipeline):
    _, _, sets, _, _ = pipeline
    es = sets["warm"]
    bad = lambda u, ex, k: (sorted(ex) + [10_000 + i for i in range(k)])[:k]
    with pytest.raises(AssertionError):
        evaluate(bad, es, "all")
