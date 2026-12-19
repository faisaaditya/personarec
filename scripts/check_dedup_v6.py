"""Periksa dampak deduplikasi rating (keputusan 19 Des 2026) pada split v6.

1. Split v6 tidak bergeser: berkas beku masih ber-hash PRD v8, pembangunan ulang dari
   rating mentah menghasilkan byte yang sama, dan T di meta sama dengan PRD.
2. Dampak pada baris uji: split beku (segmen + T dari berkas) diterapkan ke rating
   mentah dan ke rating hasil deduplikasi, lalu dibandingkan.

Hanya angka agregat; ditulis ke data/processed/dedup_impact_v6.json (tidak masuk git).
Pemakaian: ~/venvs/personarec/bin/python scripts/check_dedup_v6.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import split as S  # noqa: E402
from personarec.data import PRD_SPLIT_SHA256, dedup_ratings, load_ratings, sha256_bytes, sha256_file  # noqa: E402

PROC = ROOT / "data" / "processed"
FROZEN, META = PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json"
KEY = ["userid", "movieId"]
PRD_T = "2015-10-03 16:28:17"


def d18_rows(test: pd.DataFrame, all_r: pd.DataFrame) -> pd.Series:
    """Penanda per baris uji: film juga dirating pengguna itu di luar 5 uji (aturan 6 / D18)."""
    r = all_r.loc[all_r["userid"].isin(set(test["userid"]))]
    rest = r.loc[~r["_row"].isin(set(test["_row"]))]
    return pd.Series(test.set_index(KEY).index.isin(rest.set_index(KEY).index), index=test.index)


def per_segment(test: pd.DataFrame, all_r: pd.DataFrame, twin_users: set) -> dict:
    flag = d18_rows(test, all_r)
    rel = test["rating"] >= S.RELEVANT_THRESHOLD
    t7 = test.loc[test["userid"].isin(twin_users)]
    rel_users = test.loc[rel, "userid"].unique()
    all_rel_hit = sum(bool(flag[rel & (test["userid"] == u)].all()) for u in rel_users)
    return {
        "test_rows": len(test),
        "users": int(test["userid"].nunique()),
        "twin_users_in_test": int(t7["userid"].nunique()),
        "twin_users_test_rows": len(t7),
        "twin_users_distinct_test_films": int(t7.drop_duplicates(KEY).shape[0]),
        "twin_users_test_rows_per_user": sorted(t7.groupby("userid").size().tolist()),
        "rows_with_film_repeated_in_test": int(test.duplicated(KEY, keep=False).sum()),
        "d18_rows_film_rated_outside_test": int(flag.sum()),
        "d18_users": int(test.loc[flag, "userid"].nunique()),
        "eligible_users_all_relevant_films_hit_by_d18": int(all_rel_hit),
    }


def main() -> int:
    raw = load_ratings(ROOT / "data" / "raw" / "ratings.csv")
    raw["_row"] = range(len(raw))
    ded = dedup_ratings(raw)
    meta = json.loads(META.read_text(encoding="utf-8"))

    # 1. split tidak bergeser
    rebuilt = S.build_split(raw)
    checks = {
        "frozen_file_sha256_equals_prd": sha256_file(FROZEN) == PRD_SPLIT_SHA256,
        "rebuilt_from_raw_sha256_equals_prd": sha256_bytes(S.frozen_csv_bytes(rebuilt.segments())) == PRD_SPLIT_SHA256,
        "meta_T_equals_prd": meta["T"] == PRD_T and str(pd.to_datetime(rebuilt.T, unit="s")) == PRD_T,
    }
    frozen_raw = S.load_frozen_split(FROZEN, META, raw)
    frozen_ded = S.load_frozen_split(FROZEN, META, ded)
    checks["dedup_path_uses_same_users_and_T"] = (
        frozen_ded.T == rebuilt.T
        and set(frozen_ded.cold_users) == set(rebuilt.cold_users)
        and set(frozen_ded.warm_users) == set(rebuilt.warm_users)
    )
    t_if_recomputed = S.compute_T(ded.loc[ded["userid"].isin(set(rebuilt.warm_users))])

    twin_users = set(raw.loc[raw.duplicated(KEY), "userid"])
    out = {
        "split_unchanged_checks": checks,
        "T_frozen": PRD_T,
        "T_if_recomputed_after_dedup_NOT_USED": str(pd.to_datetime(t_if_recomputed, unit="s")),
        "rows_removed_by_dedup": len(raw) - len(ded),
        "twin_users": len(twin_users),
        "twin_users_cold": len(twin_users & set(rebuilt.cold_users)),
        "twin_users_warm": len(twin_users & set(rebuilt.warm_users)),
    }
    for name, sp, src in (("before_dedup", frozen_raw, raw), ("after_dedup", frozen_ded, ded)):
        out[name] = {
            "warm_test": per_segment(sp.warm_test, src, twin_users),
            "cold_test": per_segment(sp.cold_test, src, twin_users),
            "cold_context_twin_users_rows": int(sp.cold_context["userid"].isin(twin_users).sum()),
            "stats": S.split_stats(sp),
        }
    b, a = out["before_dedup"]["stats"], out["after_dedup"]["stats"]
    out["stats_changed"] = {k: [b[k], a[k]] for k in b if b[k] != a[k]}

    print(json.dumps(out, indent=2, ensure_ascii=False))
    (PROC / "dedup_impact_v6.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
