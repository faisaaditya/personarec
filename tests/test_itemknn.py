"""Tes ItemKNN dan split validasi (data sintetis)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import personarec.data as D
from personarec import split as S
from personarec.baselines import ItemKNN
from personarec.evaluation import build_eval_sets, training_ratings, validation_split
from test_dedup import with_twins
from test_split import make_ratings


def tiny():
    # a:{1,2}  b:{1,2,3}  c:{3,4}  -> n1=2 n2=2 n3=2 n4=1
    return pd.DataFrame({"userid": list("aabbbcc"), "movieId": [1, 2, 1, 2, 3, 3, 4]})


def test_cosine_binary_hand_computed():
    m = ItemKNN(max_k=3).fit(tiny(), catalog=[1, 2, 3, 4, 5])
    s = m.scores([1])
    # cos(1,2)=2/(√2√2)=1 ; cos(1,3)=1/(√2√2)=0,5 ; cos(1,4)=0
    assert s.to_dict() == pytest.approx({2: 1.0, 3: 0.5})
    s = m.scores([3])
    assert s.to_dict() == pytest.approx({1: 0.5, 2: 0.5, 4: 1 / np.sqrt(2)})


def test_score_sums_over_history_and_ignores_unknown_items():
    m = ItemKNN(max_k=3).fit(tiny(), catalog=[1, 2, 3, 4, 5])
    s = m.scores([1, 2, 999])
    assert s.to_dict() == pytest.approx({1: 1.0, 2: 1.0, 3: 1.0})
    assert m.scores([999]).empty


def test_neighbor_tiebreak_and_k_truncation():
    m = ItemKNN(max_k=3).fit(tiny(), catalog=[1, 2, 3, 4, 5])
    # tetangga film 3: 4 (0,707), lalu 1 dan 2 seri (0,5) -> movieId menaik
    pos3 = m.item_pos_[3]
    assert [int(m.items_[i]) for i in m.neighbors_[pos3]] == [4, 1, 2]
    assert m.set_k(2).scores([3]).to_dict() == pytest.approx({4: 1 / np.sqrt(2), 1: 0.5})
    with pytest.raises(ValueError):
        m.set_k(10)


def test_recommend_excludes_and_fills_with_popularity():
    m = ItemKNN(max_k=3).fit(tiny(), catalog=[1, 2, 3, 4, 5])
    recs, n_fill = m.recommend([1], excluded=frozenset({1, 3}), n=4)
    # skor: 2 (1,0); 3 dikecualikan -> isi popularity [1,2,3,4,5] tanpa 1,2,3 -> 4, 5
    assert recs == [2, 4, 5] and n_fill == 2
    recs, n_fill = m.recommend([1], excluded=frozenset(), n=2)
    assert recs == [2, 3] and n_fill == 0


def test_block_size_does_not_change_result():
    r = make_ratings()
    a = ItemKNN(max_k=20, block=1).fit(r, set(r["movieId"]))
    b = ItemKNN(max_k=20, block=4096).fit(r, set(r["movieId"]))
    assert np.array_equal(a.neighbors_, b.neighbors_)
    assert np.allclose(a.sims_, b.sims_)


@pytest.fixture(scope="module")
def setup():
    raw = with_twins(make_ratings(n_users=60), n_copies=1, pos=5)
    frozen = S.build_split(raw)
    ded = D.dedup_ratings(raw)
    return S.apply_split(ded, frozen.cold_users, frozen.warm_users, frozen.T), ded


def test_validation_split_uses_training_only(setup):
    sp, _ = setup
    vs, tr = validation_split(sp)
    assert vs.T < sp.T
    assert (vs.warm_train["t"] < vs.T).all()
    assert ((vs.warm_test["t"] >= vs.T) & (vs.warm_test["t"] < sp.T)).all()
    key = ["userid", "movieId", "t"]
    both = pd.concat([vs.warm_train, vs.warm_test, vs.warm_test_no_train])[key]
    assert len(both.merge(tr[key], on=key)) == len(both)          # semua baris berasal dari latih
    assert set(both["userid"]).isdisjoint(set(sp.cold_users))
    assert len(vs.cold_users) == 0


def test_validation_excluded_only_from_training(setup):
    sp, _ = setup
    vs, tr = validation_split(sp)
    es = build_eval_sets(vs, tr)["warm"]
    for u, ex in es.excluded.items():
        assert ex <= set(tr.loc[tr["userid"] == u, "movieId"])


def test_itemknn_fit_ignores_test_rows(setup):
    sp, _ = setup
    cat = set(pd.concat([sp.warm_train, sp.warm_test, sp.cold_test])["movieId"])
    a = ItemKNN(max_k=20).fit(training_ratings(sp), cat)
    leaky = S.Split(**{**sp.__dict__, "warm_test": pd.concat([sp.warm_test, sp.cold_test])})
    b = ItemKNN(max_k=20).fit(training_ratings(leaky), cat)
    assert np.array_equal(a.neighbors_, b.neighbors_) and np.array_equal(a.items_, b.items_)
