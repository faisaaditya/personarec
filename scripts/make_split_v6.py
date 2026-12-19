"""Buat ulang split v6 (PRD v8) dan cocokkan semua angka dengan PRD.

Pemakaian (dari root repo):
    ~/venvs/personarec/bin/python scripts/make_split_v6.py

Keluaran (tidak masuk git, memuat userid / turunan Personality 2018):
    data/processed/split_v6_frozen.csv   userid, segment
    data/processed/split_v6_meta.json    T, seed, cara pemilihan, hash, audit

Skrip ini sengaja memakai rating MENTAH (tanpa deduplikasi), karena split v6 dibekukan
dari data mentah; deduplikasi sebelum langkah ini akan menggeser T. Pelatihan dan
evaluasi memakai ``load_ratings_dedup`` + ``split.load_frozen_split`` (lihat
docs/split_v6.md, keputusan 19 Des 2026).

Skrip berhenti dengan kode keluar 1 dan TIDAK menulis berkas jika hash input
atau salah satu angka tidak cocok dengan PRD v8.
"""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import split as S  # noqa: E402
from personarec.data import (  # noqa: E402
    PRD_INPUT_SHA256,
    PRD_SPLIT_SHA256,
    load_personality,
    load_ratings,
    sha256_bytes,
    sha256_file,
)

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Angka PRD v8 (bagian Data dan sumber, Split, Hasil pembekuan split, Edge cases).
PRD_EXPECTED = {
    "personality_rows": 1834,
    "personality_unique_userid": 1820,
    "personality_extra_rows": 14,
    "personality_extra_rows_fully_identical": 13,
    "personality_userid_with_differing_rows": 1,
    "rating_rows": 1028751,
    "rating_unique_movies": 35196,
    "rating_ts_min": "1997-09-17 16:40:20",
    "rating_ts_max": "2019-01-25 01:31:17",
    "rating_tie_share_pct_1dp": 6.0,
    "users_below_threshold": 1,
    "movies_mapped_to_32m": 32902,
    "movies_unmapped": 2294,
    "unmapped_ratings": 17604,
    "unmapped_ratings_ge4": 7518,
    "eligible_users": 1819,
    "cold_users": 364,
    "warm_users": 1455,
    "T": "2015-10-03 16:28:17",
    "warm_without_rating_ge_T": 401,
    "warm_with_rating_ge_T": 1054,
    "warm_with_train_history": 1030,
    "warm_test_without_train": 24,
    "warm_eligible_all_items": 868,
    "warm_eligible_seen_items": 667,
    "cold_eligible_all_items": 324,
    "cold_eligible_seen_items": 274,
    "cold_test_rows": 1820,
    "cold_test_rows_ge_T": 1276,
    "cold_test_rows_lt_T": 544,
    "cold_test_rows_unseen": 488,
    "warm_test_rows": 4941,
    "warm_test_rows_unseen": 1940,
}

SELECTION_METHOD = (
    "userid eligible diurutkan menaik (urutan string); "
    "np.random.default_rng(42).choice(1819, 364, replace=False) memilih indeks cold start"
)


# ---------------------------------------------------------------- data checks
def data_stats(ratings: pd.DataFrame, pers_summary: dict) -> dict:
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId"])
    ml_ids = set(movies["movieId"])
    ids = pd.Series(ratings["movieId"].unique())
    unmapped = ~ratings["movieId"].isin(ml_ids)
    counts = ratings.groupby("userid").size()
    tie = ratings.duplicated(["userid", "t"], keep="first").mean() * 100
    return {
        "personality_rows": pers_summary["rows"],
        "personality_unique_userid": pers_summary["unique_userid"],
        "personality_extra_rows": pers_summary["extra_rows"],
        "personality_extra_rows_fully_identical": pers_summary["extra_rows_fully_identical"],
        "personality_userid_with_differing_rows": pers_summary["userid_with_differing_rows"],
        "rating_rows": len(ratings),
        "rating_unique_movies": int(ratings["movieId"].nunique()),
        "rating_ts_min": str(ratings["timestamp"].min()),
        "rating_ts_max": str(ratings["timestamp"].max()),
        "rating_tie_share_pct_1dp": round(float(tie), 1),
        "users_below_threshold": int((counts < S.MIN_RATINGS).sum()),
        "movies_mapped_to_32m": int(ids.isin(ml_ids).sum()),
        "movies_unmapped": int((~ids.isin(ml_ids)).sum()),
        "unmapped_ratings": int(unmapped.sum()),
        "unmapped_ratings_ge4": int((unmapped & (ratings["rating"] >= 4)).sum()),
    }


# ------------------------------------------------- audit: 30 cara pemilihan
SELECTORS = {
    "default_rng.permutation[:364]": lambda n, k: np.random.default_rng(42).permutation(n)[:k],
    "default_rng.choice": lambda n, k: np.random.default_rng(42).choice(n, k, replace=False),
    "default_rng.shuffle[:364]": lambda n, k: _shuffled(np.random.default_rng(42), n)[:k],
    "default_rng.permutation[-364:]": lambda n, k: np.random.default_rng(42).permutation(n)[-k:],
    "RandomState.permutation[:364]": lambda n, k: np.random.RandomState(42).permutation(n)[:k],
    "RandomState.choice": lambda n, k: np.random.RandomState(42).choice(n, k, replace=False),
    "RandomState.shuffle[:364]": lambda n, k: _shuffled(np.random.RandomState(42), n)[:k],
    "RandomState.permutation[-364:]": lambda n, k: np.random.RandomState(42).permutation(n)[-k:],
    "pandas.sample(n=364)": lambda n, k: pd.Series(np.arange(n)).sample(n=k, random_state=42).to_numpy(),
    "pandas.sample(frac=0.2)": lambda n, k: pd.Series(np.arange(n)).sample(frac=0.2, random_state=42).to_numpy(),
}


def _shuffled(rng, n):
    a = np.arange(n)
    rng.shuffle(a)
    return a


def user_orders(ratings: pd.DataFrame, pers: pd.DataFrame) -> dict[str, np.ndarray]:
    elig = set(S.eligible_users(ratings))
    return {
        "userid diurutkan menaik": np.array(sorted(elig), dtype=object),
        "urutan kemunculan di ratings.csv": np.array([u for u in pd.unique(ratings["userid"]) if u in elig], dtype=object),
        "urutan kemunculan di personality-data.csv": np.array([u for u in pd.unique(pers["userid"]) if u in elig], dtype=object),
    }


AUDIT_KEYS = [
    "T", "warm_without_rating_ge_T", "warm_test_without_train", "warm_eligible_all_items",
    "warm_eligible_seen_items", "cold_eligible_all_items", "cold_eligible_seen_items", "cold_test_rows_lt_T",
]


def method_search(ratings: pd.DataFrame, pers: pd.DataFrame) -> list[dict]:
    rows = []
    for order_name, ids in user_orders(ratings, pers).items():
        n, k = len(ids), S.n_cold_users(len(ids))
        for sel_name, sel in SELECTORS.items():
            st = S.split_stats(S.build_split(ratings, cold_users=ids[sel(n, k)]))
            res = {key: st[key] for key in AUDIT_KEYS}
            rows.append({
                "user_order": order_name,
                "selector": sel_name,
                **res,
                "matches_prd_all": all(res[key] == PRD_EXPECTED[key] for key in AUDIT_KEYS),
            })
    return rows


# ------------------------------------------- audit: format file vs cff0a085
def _ordered_tables(split: S.Split, ratings: pd.DataFrame) -> dict[str, pd.DataFrame]:
    seg = split.segments()  # kanonik: cold dulu, lalu userid
    by_user = seg.sort_values("userid", kind="mergesort")
    warm_first = seg.sort_values(["segment", "userid"], ascending=[False, True], kind="mergesort")
    selection = pd.DataFrame({
        "userid": np.concatenate([split.cold_users, split.warm_users]),
        "segment": [S.SEGMENT_COLD] * len(split.cold_users) + [S.SEGMENT_WARM] * len(split.warm_users),
    })
    pos = {u: i for i, u in enumerate(pd.unique(ratings["userid"]))}
    by_file = seg.assign(_p=seg["userid"].map(pos)).sort_values("_p").drop(columns="_p")
    return {
        "urut userid": by_user,
        "cold start dulu, lalu userid": seg,
        "hangat dulu, lalu userid": warm_first,
        "urutan pilihan generator (cold), lalu hangat urut userid": selection,
        "urutan kemunculan di ratings.csv": by_file,
    }


COLUMN_NAMES = [("userid", "segment"), ("userid", "segmen"), ("user_id", "segment"), ("userId", "segment"), ("useri", "segment")]
LABELS = [("cold_start", "warm"), ("cold", "warm"), ("coldstart", "warm"), ("cold_start", "hangat"), ("cold", "hangat")]


def _variant_bytes(table, cols, labels, index, lineterminator) -> bytes:
    t = table.reset_index(drop=True).copy()
    t["segment"] = t["segment"].map({S.SEGMENT_COLD: labels[0], S.SEGMENT_WARM: labels[1]})
    t.columns = list(cols)
    buf = io.StringIO()
    t.to_csv(buf, index=index, lineterminator=lineterminator)
    return buf.getvalue().encode("utf-8")


def format_search(split: S.Split, ratings: pd.DataFrame) -> dict:
    """Audit: format wajar mana yang menghasilkan hash berawalan sama dengan PRD v8."""
    tables = _ordered_tables(split, ratings)
    tried, hits = 0, []
    for order_name, table in tables.items():
        for cols in COLUMN_NAMES:
            for labels in LABELS:
                for index in (False, True):
                    for lt in ("\n", "\r\n"):
                        tried += 1
                        h = sha256_bytes(_variant_bytes(table, cols, labels, index, lt))
                        if h.startswith(PRD_SPLIT_SHA256[:8]):
                            hits.append({"row_order": order_name, "columns": list(cols), "labels": list(labels),
                                         "index": index, "lineterminator": repr(lt), "sha256": h})
    return {
        "target_prefix": PRD_SPLIT_SHA256[:8],
        "dimensions": {
            "row_order": list(tables),
            "columns": [list(c) for c in COLUMN_NAMES],
            "segment_labels": [list(lab) for lab in LABELS],
            "index": [False, True],
            "lineterminator": ["\\n", "\\r\\n"],
            "encoding": "utf-8 tanpa BOM, pandas.to_csv",
        },
        "n_tried": tried,
        "hits": hits,
    }


# ---------------------------------------------------------------------- main
def main() -> int:
    print("== Hash input ==")
    hashes = {}
    for name, expected in PRD_INPUT_SHA256.items():
        hashes[name] = sha256_file(RAW / name)
        print(f"{name:22s} {'cocok' if hashes[name] == expected else 'BEDA'}")
    if hashes != PRD_INPUT_SHA256:
        print("Hash input tidak cocok dengan PRD v8. Berhenti.")
        return 1

    ratings = load_ratings(RAW / "ratings.csv")
    pers, pers_summary = load_personality(RAW / "personality-data.csv")

    split = S.build_split(ratings)
    got = {**data_stats(ratings, pers_summary), **S.split_stats(split)}

    print("\n== PRD v8 vs hasil ==")
    print(f"{'keterangan':42s} {'PRD':>22s} {'hasil':>22s}")
    mismatches = []
    for key, exp in PRD_EXPECTED.items():
        ok = got[key] == exp
        if not ok:
            mismatches.append(key)
        print(f"{key:42s} {str(exp):>22s} {str(got[key]):>22s}  {'✓' if ok else 'BEDA'}")
    if mismatches:
        print(f"\nTidak cocok: {mismatches}. Berhenti tanpa menulis berkas.")
        return 1

    print("\n== Audit cara pemilihan (10 fungsi x 3 urutan) ==")
    search = method_search(ratings, pers)
    for row in search:
        print(f"{row['user_order']:44s} {row['selector']:32s} T={row['T']}  {'COCOK' if row['matches_prd_all'] else ''}")
    n_match = sum(r["matches_prd_all"] for r in search)
    print(f"{n_match} dari {len(search)} cara cocok dengan semua angka PRD.")

    print("\n== Audit format berkas vs hash PRD ==")
    fmt = format_search(split, ratings)
    print(f"{fmt['n_tried']} format dicoba, {len(fmt['hits'])} berawalan {fmt['target_prefix']}")

    content = S.frozen_csv_bytes(split.segments())
    split_hash = sha256_bytes(content)
    print(f"Hash berkas kanonik: {split_hash}")
    if split_hash != PRD_SPLIT_SHA256:
        print("Hash split_v6_frozen.csv tidak sama dengan PRD v8. Berhenti tanpa menulis berkas.")
        return 1
    hash_note = "format kanonik mereproduksi hash PRD v8 secara penuh"

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split_v6_frozen.csv").write_bytes(content)

    meta = {
        "split_version": "v6",
        "prd_version": "v8",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": "memulihkan split v6 yang sudah dibekukan, bukan membuat split baru",
        "T": str(pd.to_datetime(split.T, unit="s")),
        "T_epoch_seconds": split.T,
        "seed": S.SEED,
        "rules": {
            "min_ratings": S.MIN_RATINGS,
            "cold_fraction": S.COLD_FRACTION,
            "n_cold": len(split.cold_users),
            "selection_method": SELECTION_METHOD,
            "selection_method_source": (
                "tidak tertulis di PRD v8; direkonstruksi dari kecocokan angka "
                "(audit selection_method_search), disetujui Faisa 19 Des 2026"
            ),
            "rating_order": "(timestamp, movieId) menaik, sort stabil (mergesort) per pengguna",
            "T_rule": "kuantil 0,8 interpolasi linear atas detik epoch semua rating pengguna hangat, floor ke detik",
            "warm_train": "t < T",
            "warm_test": "5 rating terakhir dengan t >= T; pengguna tanpa rating latih dikeluarkan",
            "cold_test": "5 rating terakhir", "cold_context_k5": "5 rating pertama",
            "relevant": "rating >= 4.0",
            "seen_items": "movieId yang punya rating di latih hangat (t < T)",
            "deduplication": "rating tidak dideduplikasi; file kepribadian: baris pertama per userid",
        },
        "input_sha256": hashes,
        "split_file": {
            "name": "split_v6_frozen.csv",
            "sha256": split_hash,
            "prd_v8_sha256": PRD_SPLIT_SHA256,
            "matches_prd_hash": split_hash == PRD_SPLIT_SHA256,
            "format": {"columns": ["userid", "segment"], "segment_labels": [S.SEGMENT_COLD, S.SEGMENT_WARM],
                       "index": False, "lineterminator": "\\n", "encoding": "utf-8",
                       "row_order": "segmen (cold lalu warm), lalu userid menaik"},
            "note": hash_note,
        },
        "stats": got,
        "prd_v8_comparison": {"all_match": True, "keys_checked": list(PRD_EXPECTED)},
        "selection_method_search": search,
        "format_search": fmt,
    }
    (OUT / "split_v6_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDitulis: {OUT / 'split_v6_frozen.csv'} (sha256 {split_hash})")
    print(f"Ditulis: {OUT / 'split_v6_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
