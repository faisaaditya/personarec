"""Tes split v6 pada data sintetis (tidak membaca data/raw)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from personarec import split as S
from personarec.data import EPOCH, load_personality, load_ratings, sha256_bytes, sha256_file

DAY = 86_400


def make_ratings(n_users: int = 40, seed: int = 0) -> pd.DataFrame:
    """Pengguna u000.. dengan 10–40 rating; beberapa seri timestamp disengaja."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_users):
        uid = f"u{i:03d}"
        n = int(rng.integers(10, 41))
        start = int(rng.integers(0, 2000)) * DAY
        times = start + np.sort(rng.integers(0, 800, n)) * DAY
        times[1] = times[0]  # seri pada detik yang sama
        movies = rng.choice(500, n, replace=False)
        ratings = rng.choice(np.arange(1, 11) / 2, n)
        rows += [(uid, int(m), float(r), int(t)) for m, r, t in zip(movies, ratings, times)]
    df = pd.DataFrame(rows, columns=["userid", "movieId", "rating", "t"])
    df["timestamp"] = EPOCH + pd.to_timedelta(df["t"], unit="s")
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)  # acak urutan file


@pytest.fixture(scope="module")
def ratings() -> pd.DataFrame:
    return make_ratings()


@pytest.fixture(scope="module")
def split(ratings) -> S.Split:
    return S.build_split(ratings)


# ---------------------------------------------------------------- urutan
def test_sort_breaks_ties_by_movieid():
    df = pd.DataFrame({"userid": ["a"] * 3, "movieId": [9, 3, 5], "rating": [1.0] * 3, "t": [10, 10, 5]})
    assert S.sort_ratings(df)["movieId"].tolist() == [5, 3, 9]


def test_sort_independent_of_file_order(ratings):
    a = S.sort_ratings(ratings)
    b = S.sort_ratings(ratings.sample(frac=1, random_state=99))
    pd.testing.assert_frame_equal(a, b)


# ----------------------------------------------------- pemilihan pengguna
def test_eligibility_threshold():
    df = pd.DataFrame({"userid": ["a"] * 15 + ["b"] * 14, "movieId": range(29), "rating": 3.0, "t": range(29)})
    assert S.eligible_users(df).tolist() == ["a"]


def test_n_cold_matches_prd():
    assert S.n_cold_users(1819) == 364


def test_select_cold_is_default_rng_choice_on_sorted_ids():
    ids = [f"u{i:03d}" for i in range(50)]
    expected = np.array(sorted(ids), dtype=object)[np.random.default_rng(42).choice(50, 10, replace=False)]
    shuffled = list(np.random.default_rng(1).permutation(ids))
    got = S.select_cold_users(shuffled, 10, seed=42)
    assert got.tolist() == expected.tolist()
    assert len(set(got)) == 10


def test_cold_and_warm_partition_eligible(ratings, split):
    elig = set(S.eligible_users(ratings))
    cold, warm = set(split.cold_users), set(split.warm_users)
    assert cold.isdisjoint(warm)
    assert cold | warm == elig
    assert len(cold) == S.n_cold_users(len(elig))


# ------------------------------------------------------------------- T
def test_T_is_80pct_quantile_of_warm_timestamps(ratings, split):
    w = ratings[ratings["userid"].isin(set(split.warm_users))]
    assert split.T == int(np.floor(np.quantile(w["t"], 0.8)))


def test_T_ignores_rating_values(ratings, split):
    changed = ratings.assign(rating=5.0 - ratings["rating"])
    assert S.build_split(changed).T == split.T


# ------------------------------------------------------------- kebocoran
def test_no_cold_user_in_train(split):
    assert set(split.warm_train["userid"]).isdisjoint(set(split.cold_users))


def test_no_warm_train_at_or_after_T(split):
    assert (split.warm_train["t"] < split.T).all()


def test_warm_test_is_last_five_at_or_after_T(ratings, split):
    assert (split.warm_test["t"] >= split.T).all()
    post = S.sort_ratings(ratings[ratings["userid"].isin(set(split.warm_users)) & (ratings["t"] >= split.T)])
    expected = post.groupby("userid").tail(5)
    got = pd.concat([split.warm_test, split.warm_test_no_train]).sort_values(["userid", "t", "movieId"])
    assert len(got) == len(expected)
    assert got[["userid", "movieId", "t"]].values.tolist() == expected[["userid", "movieId", "t"]].values.tolist()


def test_warm_test_users_have_train(split):
    assert set(split.warm_test["userid"]) <= set(split.warm_train["userid"])
    assert set(split.warm_test_no_train["userid"]).isdisjoint(set(split.warm_train["userid"]))


def test_cold_context_and_test(ratings, split):
    s = S.sort_ratings(ratings[ratings["userid"].isin(set(split.cold_users))])
    for uid, g in s.groupby("userid"):
        ctx = split.cold_context[split.cold_context["userid"] == uid]
        tst = split.cold_test[split.cold_test["userid"] == uid]
        assert ctx["movieId"].tolist() == g["movieId"].head(5).tolist()
        assert tst["movieId"].tolist() == g["movieId"].tail(5).tolist()
        assert len(g) >= 15  # dengan >= 15 rating, konteks dan uji tidak tumpang tindih


def test_split_deterministic(ratings, split):
    again = S.build_split(ratings.sample(frac=1, random_state=7))
    assert again.T == split.T
    assert again.cold_users.tolist() == split.cold_users.tolist()
    pd.testing.assert_frame_equal(again.warm_train, split.warm_train)
    pd.testing.assert_frame_equal(again.warm_test, split.warm_test)
    pd.testing.assert_frame_equal(again.cold_test, split.cold_test)
    assert S.frozen_csv_bytes(again.segments()) == S.frozen_csv_bytes(split.segments())


# ------------------------------------------------------------ statistik
def test_eligibility_counts_on_tiny_example():
    # relevan = rating >= 4; versi item terlihat hanya menghitung film di 'seen'
    test = pd.DataFrame({"userid": ["a", "a", "b"], "movieId": [1, 2, 3], "rating": [4.0, 2.0, 3.5]})
    assert S._n_eligible(test) == 1
    assert S._n_eligible(test, seen={2}) == 0
    assert S._n_eligible(test, seen={1}) == 1


def test_fixture_covers_all_branches(ratings, split):
    st = S.split_stats(split)
    assert (ratings.groupby("userid").size() < S.MIN_RATINGS).any()
    assert st["warm_without_rating_ge_T"] > 0
    assert st["warm_test_without_train"] > 0
    assert st["cold_test_rows_lt_T"] > 0 and st["cold_test_rows_ge_T"] > 0
    assert st["warm_eligible_seen_items"] > 0 and st["cold_test_rows_unseen"] > 0


def test_stats_consistent(split):
    st = S.split_stats(split)
    assert st["warm_with_rating_ge_T"] + st["warm_without_rating_ge_T"] == st["warm_users"]
    assert st["warm_with_train_history"] + st["warm_test_without_train"] == st["warm_with_rating_ge_T"]
    assert st["cold_test_rows_ge_T"] + st["cold_test_rows_lt_T"] == st["cold_test_rows"]
    assert st["warm_eligible_seen_items"] <= st["warm_eligible_all_items"]


# ---------------------------------------------------------- berkas beku
def test_frozen_csv_format(split):
    content = S.frozen_csv_bytes(split.segments()).decode()
    lines = content.split("\n")
    assert lines[0] == "userid,segment"
    assert content.endswith("\n") and "\r" not in content
    segs = [ln.split(",")[1] for ln in lines[1:-1]]
    n_cold = len(split.cold_users)
    assert segs == ["cold"] * n_cold + ["warm"] * (len(segs) - n_cold)
    users = [ln.split(",")[0] for ln in lines[1:-1]]
    assert users[:n_cold] == sorted(users[:n_cold]) and users[n_cold:] == sorted(users[n_cold:])


def test_frozen_roundtrip(tmp_path, split):
    p = tmp_path / "f.csv"
    p.write_bytes(S.frozen_csv_bytes(split.segments()))
    pd.testing.assert_frame_equal(S.read_frozen_segments(p), split.segments().astype(str))
    assert sha256_file(p) == sha256_bytes(p.read_bytes())


# ---------------------------------------------------------------- loader
def test_load_ratings_handles_spaces(tmp_path):
    p = tmp_path / "ratings.csv"
    p.write_text(
        "useri, movie_id, rating, tstamp \n"
        "abc, 1, 5, 2001-09-10 17:19:56 \n"
        "abc, 2, 3.5, 2001-09-10 17:19:56 \n"
    )
    df = load_ratings(p)
    assert df.columns.tolist() == ["userid", "movieId", "rating", "timestamp", "t"]
    assert df["userid"].tolist() == ["abc", "abc"]
    assert df["t"].iloc[0] == int(pd.Timestamp("2001-09-10 17:19:56").timestamp())


def test_load_personality_keeps_first_row(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text(
        "userid, openness, extraversion\n"
        "a, 5.0, 1.0\n"
        "a, 5.0, 1.0\n"     # identik penuh
        "b, 2.0, 3.0\n"
        "b, 6.0, 3.0\n"     # userid sama, isi berbeda
    )
    df, summary = load_personality(p)
    assert df["userid"].tolist() == ["a", "b"]
    assert df.loc[df["userid"] == "b", "openness"].item() == 2.0
    assert summary == {"rows": 4, "unique_userid": 2, "extra_rows": 2,
                       "extra_rows_fully_identical": 1, "userid_with_differing_rows": 1}
