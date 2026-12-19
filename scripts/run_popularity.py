"""Baseline popularity pada protokol PersonaRec (PRD v8 + keputusan 19 Des 2026).

Pemakaian: ~/venvs/personarec/bin/python scripts/run_popularity.py
Keluaran: data/processed/results_popularity_v6.json (tidak masuk git; angka agregat).
Berhenti (kode 1) jika jumlah pengguna eligible tidak sama dengan PRD.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import metrics as M  # noqa: E402
from personarec.baselines import Popularity  # noqa: E402
from personarec.data import load_ratings_dedup  # noqa: E402
from personarec.evaluation import SEGMENTS, build_eval_sets, evaluate, training_ratings  # noqa: E402
from personarec.split import load_frozen_split  # noqa: E402

PROC = ROOT / "data" / "processed"
PRD_ELIGIBLE = {("warm", "all"): 869, ("warm", "seen"): 667, ("cold_k0", "all"): 324,
                ("cold_k0", "seen"): 274, ("cold_k5", "all"): 324, ("cold_k5", "seen"): 274}
CATALOG_SIZE = 35_196


def main() -> int:
    ratings = load_ratings_dedup(ROOT / "data" / "raw" / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    sets = build_eval_sets(split, ratings)
    catalog = set(ratings["movieId"])
    if len(catalog) != CATALOG_SIZE:
        print(f"Katalog {len(catalog)} film, bukan {CATALOG_SIZE}. Berhenti.")
        return 1

    pop = Popularity().fit(training_ratings(split), catalog)
    rec = lambda u, excluded, k: pop.recommend(excluded, k)  # noqa: E731

    results, per_user_cache = {}, {}
    for seg in SEGMENTS:
        es = sets[seg]
        for version in ("all", "seen"):
            per_user, recs = evaluate(rec, es, version)
            n = len(per_user)
            if n != PRD_ELIGIBLE[(seg, version)]:
                print(f"{seg}/{version}: {n} pengguna eligible, PRD {PRD_ELIGIBLE[(seg, version)]}. Berhenti.")
                return 1
            idx = M.bootstrap_indices(n)
            results[f"{seg}/{version}"] = {
                "n_users": n,
                "metrics": {m: M.bootstrap_ci(per_user[m].to_numpy(), idx) for m in M.METRICS},
                "catalog_coverage": len({i for r in recs.values() for i in r}) / CATALOG_SIZE,
                "distinct_items_recommended": len({i for r in recs.values() for i in r}),
            }
            per_user_cache[(seg, version)] = per_user

    k0_equals_k5 = all(
        per_user_cache[("cold_k0", v)].equals(per_user_cache[("cold_k5", v)]) for v in ("all", "seen")
    )
    unseen = {
        seg: round(float((~sets[seg].test["movieId"].isin(sets[seg].seen_items)).mean() * 100), 1)
        for seg in ("warm", "cold_k0")
    }

    out = {
        "model": "popularity",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": "PRD v8 + 19 Des 2026 (dedup; docs/baseline_popularity.md)",
        "split_sha256": "cff0a085c56e500c0d72b7b4be1734b3d45ecf3d341641caf08d7d6d567aef65",
        "train_rows": int(len(split.warm_train)),
        "catalog_size": CATALOG_SIZE,
        "bootstrap": {"n": M.N_BOOTSTRAP, "seed": M.BOOTSTRAP_SEED, "level": M.CI_LEVEL, "method": "persentil"},
        "top10_global": [int(m) for m in pop.ranking_[:10]],
        "cold_k0_equals_k5": bool(k0_equals_k5),
        "unseen_test_rows_pct": unseen,
        "results": results,
    }
    (PROC / "results_popularity_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"Latih: {out['train_rows']} rating. K=0 sama dengan K=5: {k0_equals_k5}")
    head = ["NDCG@10", "Recall@10", "HR@10", "MAP@10", "NDCG@3", "NDCG@5", "HR@3", "HR@5"]
    for key, r in results.items():
        print(f"\n{key} (n={r['n_users']}, coverage {r['distinct_items_recommended']} film)")
        for m in head:
            x = r["metrics"][m]
            print(f"  {m:9s} {x['mean']:.4f}  [{x['ci_low']:.4f}, {x['ci_high']:.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
