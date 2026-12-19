"""Tes deduplikasi rating (keputusan 19 Des 2026) dan jalur split beku."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import personarec.data as D
from personarec import split as S
from test_split import make_ratings


def with_twins(ratings: pd.DataFrame, n_copies: int = 3, pos: int = 1) -> pd.DataFrame:
    """Gandakan rating ke-``pos`` dari belakang tiap pengguna (identik penuh), seperti di
    data asli. ``pos=5`` membuat kembaran yang melintasi batas 5 uji (kasus D18)."""
    nth = S.sort_ratings(ratings).groupby("userid").nth(-pos)
    return pd.concat([ratings] + [nth] * n_copies, ignore_index=True)


# ----------------------------------------------------------- dedup_ratings
def test_dedup_one_row_per_pair_keeps_first():
    df = pd.DataFrame({"userid": ["a", "a", "a", "b"], "movieId": [1, 1, 2, 1],
                       "rating": [4.0, 4.0, 3.0, 2.0], "t": [5, 5, 6, 7], "tag": ["x", "y", "z", "w"]})
    out = D.dedup_ratings(df)
    assert out[["userid", "movieId"]].values.tolist() == [["a", 1], ["a", 2], ["b", 1]]
    assert out["tag"].tolist() == ["x", "z", "w"]  # baris pertama menurut urutan file


def test_dedup_noop_and_idempotent():
    r = make_ratings()
    pd.testing.assert_frame_equal(D.dedup_ratings(r), r.reset_index(drop=True))
    once = D.dedup_ratings(with_twins(r))
    pd.testing.assert_frame_equal(D.dedup_ratings(once), once)
    assert not once.duplicated(["userid", "movieId"]).any()
    assert len(once) == len(r)


@pytest.mark.parametrize("col,val", [("rating", 1.0), ("t", 99)])
def test_dedup_refuses_non_identical_twins(col, val):
    df = pd.DataFrame({"userid": ["a", "a"], "movieId": [1, 1], "rating": [4.0, 4.0], "t": [5, 5]})
    df.loc[1, col] = val
    with pytest.raises(ValueError):
        D.dedup_ratings(df)


def test_load_ratings_dedup(tmp_path):
    p = tmp_path / "ratings.csv"
    p.write_text("useri, movie_id, rating, tstamp \n"
                 "abc, 1, 5, 2001-09-10 17:19:56 \n"
                 "abc, 1, 5, 2001-09-10 17:19:56 \n"
                 "abc, 2, 3.5, 2001-09-10 17:19:57 \n")
    assert len(D.load_ratings(p)) == 3
    assert D.load_ratings_dedup(p)["movieId"].tolist() == [1, 2]


# ------------------------------------------------------ split beku + dedup
def test_build_split_equals_apply_split():
    r = make_ratings()
    a = S.build_split(r)
    b = S.apply_split(r, a.cold_users, a.warm_users, a.T)
    for f in ("warm_train", "warm_test", "warm_test_no_train", "cold_context", "cold_test"):
        pd.testing.assert_frame_equal(getattr(a, f), getattr(b, f))


def test_apply_split_keeps_given_T():
    """Split beku + dedup tidak menghitung ulang T, walaupun T hasil hitung ulang bergeser."""
    twins = with_twins(make_ratings(), n_copies=30)
    frozen = S.build_split(twins)                       # split dibuat dari data mentah berkembar
    ded = D.dedup_ratings(twins)
    assert S.build_split(ded).T != frozen.T             # prasyarat: hitung ulang akan bergeser
    sp = S.apply_split(ded, frozen.cold_users, frozen.warm_users, frozen.T)
    assert sp.T == frozen.T
    assert (sp.warm_train["t"] < frozen.T).all() and (sp.warm_test["t"] >= frozen.T).all()


def d18_hits(test: pd.DataFrame, ratings: pd.DataFrame) -> int:
    """Jumlah baris uji yang filmnya juga dirating pengguna itu di luar 5 uji (aturan 6 / D18)."""
    test_rows = set(test["_row"])
    rest = ratings.loc[ratings["userid"].isin(set(test["userid"])) & ~ratings["_row"].isin(test_rows)]
    return int(test.set_index(["userid", "movieId"]).index.isin(rest.set_index(["userid", "movieId"]).index).sum())


def test_dedup_removes_repeated_test_films_and_d18():
    # kembaran rating terakhir (film ganda di uji), lalu kembaran yang melintasi batas uji (D18)
    twins = with_twins(with_twins(make_ratings(), n_copies=1, pos=1), n_copies=1, pos=5)
    twins["_row"] = range(len(twins))
    frozen = S.build_split(twins)
    ded = D.dedup_ratings(twins)
    before = S.apply_split(twins, frozen.cold_users, frozen.warm_users, frozen.T)
    after = S.apply_split(ded, frozen.cold_users, frozen.warm_users, frozen.T)

    # kontrol positif: sebelum dedup ada film ganda di uji dan kasus D18
    assert before.cold_test.duplicated(["userid", "movieId"]).any()
    assert d18_hits(before.cold_test, twins) > 0 or d18_hits(before.warm_test, twins) > 0

    for test in (after.cold_test, after.warm_test, after.cold_context):
        assert not test.duplicated(["userid", "movieId"]).any()
        assert (test.groupby("userid").size() <= 5).all()
    assert d18_hits(after.cold_test, ded) == 0
    assert d18_hits(after.warm_test, ded) == 0


def test_load_frozen_split(tmp_path, monkeypatch):
    r = make_ratings()
    sp = S.build_split(r)
    content = S.frozen_csv_bytes(sp.segments())
    frozen, meta = tmp_path / "f.csv", tmp_path / "m.json"
    frozen.write_bytes(content)
    h = D.sha256_bytes(content)
    meta.write_text(json.dumps({"T_epoch_seconds": sp.T, "split_file": {"sha256": h}}))
    monkeypatch.setattr(D, "PRD_SPLIT_SHA256", h)
    got = S.load_frozen_split(frozen, meta, r)
    assert got.T == sp.T
    assert set(got.cold_users) == set(sp.cold_users) and set(got.warm_users) == set(sp.warm_users)
    pd.testing.assert_frame_equal(got.warm_test, sp.warm_test)


def test_load_frozen_split_rejects_wrong_hash(tmp_path, monkeypatch):
    r = make_ratings()
    sp = S.build_split(r)
    frozen, meta = tmp_path / "f.csv", tmp_path / "m.json"
    frozen.write_bytes(S.frozen_csv_bytes(sp.segments()))
    meta.write_text(json.dumps({"T_epoch_seconds": sp.T, "split_file": {"sha256": "0" * 64}}))
    monkeypatch.setattr(D, "PRD_SPLIT_SHA256", "0" * 64)
    with pytest.raises(ValueError):
        S.load_frozen_split(frozen, meta, r)
