"""Analisis rating kembar di ratings.csv Personality 2018 (hanya membaca).

Tidak mengubah data atau split. Keputusan deduplikasi ada di pemilik proyek.
Keluaran hanya angka agregat (tanpa userid), dicetak ke layar dan ditulis ke
data/processed/rating_duplicates_v6.json (tidak masuk git).

Pemakaian: ~/venvs/personarec/bin/python scripts/analyze_rating_duplicates.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import split as S  # noqa: E402
from personarec.data import load_ratings  # noqa: E402

KEY = ["userid", "movieId"]


def within(df: pd.DataFrame) -> dict:
    """Baris yang filmnya muncul >= 2 kali di set yang sama milik pengguna yang sama."""
    m = df.duplicated(KEY, keep=False)
    return {"rows": int(m.sum()), "users": int(df.loc[m, "userid"].nunique())}


def across(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Baris di a yang filmnya juga ada di b untuk pengguna yang sama."""
    m = a.set_index(KEY).index.isin(b.set_index(KEY).index)
    return {"rows": int(m.sum()), "users": int(a.loc[m, "userid"].nunique())}


def outside_test(all_r: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Baris uji yang filmnya juga dirating pengguna itu di luar 5 uji.
    Relevan untuk aturan Kandidat evaluasi (PRD 6 / D18)."""
    users = set(test["userid"])
    r = all_r.loc[all_r["userid"].isin(users)]
    test_idx = set(test["_row"])
    rest = r.loc[~r["_row"].isin(test_idx)]
    return across(test, rest)


def main() -> int:
    ratings = load_ratings(ROOT / "data" / "raw" / "ratings.csv")
    ratings["_row"] = range(len(ratings))  # penanda baris file, untuk membedakan kembar

    full_dup = ratings.duplicated(["userid", "movieId", "rating", "t"], keep="first")
    key_dup = ratings.duplicated(KEY, keep="first")
    g = ratings.loc[ratings.duplicated(KEY, keep=False)].groupby(KEY)
    size = g.size()
    out = {
        "rows_total": len(ratings),
        "extra_rows_same_user_movie": int(key_dup.sum()),
        "extra_rows_fully_identical": int(full_dup.sum()),
        "user_movie_pairs_repeated": int(len(size)),
        "pair_multiplicity": {str(k): int(v) for k, v in size.value_counts().sort_index().items()},
        "users_with_twins": int(ratings.loc[key_dup, "userid"].nunique()),
        "pairs_with_different_rating": int((g["rating"].nunique() > 1).sum()),
        "pairs_with_different_time": int((g["t"].nunique() > 1).sum()),
    }

    split = S.build_split(ratings)
    elig = set(split.cold_users) | set(split.warm_users)
    out["eligible_users_with_twins"] = int(ratings.loc[key_dup & ratings["userid"].isin(elig), "userid"].nunique())
    out["cold_users_with_twins"] = int(ratings.loc[key_dup & ratings["userid"].isin(set(split.cold_users)), "userid"].nunique())
    out["warm_users_with_twins"] = int(ratings.loc[key_dup & ratings["userid"].isin(set(split.warm_users)), "userid"].nunique())

    wt, ct, cc, tr = split.warm_test, split.cold_test, split.cold_context, split.warm_train
    warm_all = ratings.loc[ratings["userid"].isin(set(split.warm_users))]
    cold_all = ratings.loc[ratings["userid"].isin(set(split.cold_users))]
    out["warm_test"] = {
        "rows": len(wt), "users": int(wt["userid"].nunique()),
        "twin_within_test": within(wt),
        "film_also_in_train": across(wt, tr),
        "film_also_rated_outside_test": outside_test(warm_all, wt),
    }
    out["cold_test"] = {
        "rows": len(ct), "users": int(ct["userid"].nunique()),
        "twin_within_test": within(ct),
        "film_also_in_context_k5": across(ct, cc),
        "film_also_rated_outside_test": outside_test(cold_all, ct),
    }
    out["cold_context_k5"] = {"rows": len(cc), "twin_within_context": within(cc)}
    out["warm_train"] = {"rows": len(tr), "twin_within_train": within(tr)}

    # Dampak ke eligibility: pengguna yang SATU-SATUNYA film relevannya di uji adalah film kembar
    # yang juga dirating di luar uji (akan dibuang dari kandidat oleh aturan 6).
    def only_relevant_is_twin(test, all_r):
        rest_idx = all_r.loc[~all_r["_row"].isin(set(test["_row"]))].set_index(KEY).index
        t = test.assign(rel=test["rating"] >= S.RELEVANT_THRESHOLD,
                        outside=test.set_index(KEY).index.isin(rest_idx))
        rel = t.loc[t["rel"]]
        per_user = rel.groupby("userid")["outside"].all()
        return int(per_user.sum())

    out["warm_eligible_users_whose_relevant_test_films_are_all_rated_outside_test"] = only_relevant_is_twin(wt, warm_all)
    out["cold_eligible_users_whose_relevant_test_films_are_all_rated_outside_test"] = only_relevant_is_twin(ct, cold_all)

    print(json.dumps(out, indent=2, ensure_ascii=False))
    path = ROOT / "data" / "processed" / "rating_duplicates_v6.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Ditulis: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
