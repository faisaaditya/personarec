"""Tes persiapan set evaluasi dan pengaman data latih (data sintetis)."""

from __future__ import annotations

import pandas as pd
import pytest

import personarec.data as D
from personarec import split as S
from personarec.evaluation import build_eval_sets, training_ratings
from test_dedup import with_twins
from test_split import make_ratings


@pytest.fixture(scope="module")
def setup():
    raw = with_twins(make_ratings(), n_copies=1, pos=5)
    frozen = S.build_split(raw)
    ded = D.dedup_ratings(raw)
    sp = S.apply_split(ded, frozen.cold_users, frozen.warm_users, frozen.T)
    return sp, ded, build_eval_sets(sp, ded)


def test_requires_dedup(setup):
    sp, ded, _ = setup
    with pytest.raises(ValueError):
        build_eval_sets(sp, pd.concat([ded, ded.head(1)]))


def test_training_is_warm_before_T_only(setup):
    sp, _, _ = setup
    tr = training_ratings(sp)
    assert (tr["t"] < sp.T).all()
    assert set(tr["userid"]).isdisjoint(set(sp.cold_users))


def test_training_guard_detects_leak(setup):
    sp, _, _ = setup
    leaked = sp.warm_test.head(1)
    bad = S.Split(**{**sp.__dict__, "warm_train": pd.concat([sp.warm_train, leaked])})
    with pytest.raises(AssertionError):
        training_ratings(bad)
    cold_row = sp.cold_test.head(1).assign(t=sp.T - 1)
    bad = S.Split(**{**sp.__dict__, "warm_train": pd.concat([sp.warm_train, cold_row])})
    with pytest.raises(AssertionError):
        training_ratings(bad)


def test_excluded_is_user_films_outside_test(setup):
    _, ded, sets = setup
    for e in sets.values():
        for uid, g in e.test.groupby("userid"):
            films = set(ded.loc[ded["userid"] == uid, "movieId"])
            assert e.excluded[uid] == films - set(g["movieId"])
            assert e.excluded[uid].isdisjoint(set(g["movieId"]))


def test_seen_items_are_train_items(setup):
    sp, _, sets = setup
    for e in sets.values():
        assert e.seen_items == frozenset(sp.warm_train["movieId"])


def test_eligibility_versions(setup):
    _, _, sets = setup
    for e in sets.values():
        rel = e.test[e.test["rating"] >= 4]
        assert e.eligible_users("all") == sorted(rel["userid"].unique())
        assert e.eligible_users("seen") == sorted(rel.loc[rel["movieId"].isin(e.seen_items), "userid"].unique())
        assert set(e.eligible_users("seen")) <= set(e.eligible_users("all"))
    with pytest.raises(ValueError):
        sets["warm"].eligible_users("lain")


def test_cold_segments_share_test_and_k5_has_context(setup):
    sp, _, sets = setup
    pd.testing.assert_frame_equal(sets["cold_k0"].test, sets["cold_k5"].test)
    assert sets["cold_k0"].context is None
    pd.testing.assert_frame_equal(sets["cold_k5"].context, sp.cold_context)
    assert set(sets["warm"].test["userid"]) <= set(sp.warm_train["userid"])
