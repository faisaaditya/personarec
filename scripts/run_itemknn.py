"""ItemKNN: pilih k lewat validasi di dalam data latih, lalu evaluasi sekali pada uji.

Keputusan: docs/itemknn.md (19 Des 2026). Hasil eksploratif.
Pemakaian: ~/venvs/personarec/bin/python scripts/run_itemknn.py
Keluaran: data/processed/results_itemknn_v6.json (tidak masuk git; angka agregat).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import metrics as M  # noqa: E402
from personarec.baselines import ItemKNN, Popularity  # noqa: E402
from personarec.data import load_ratings_dedup  # noqa: E402
from personarec.evaluation import (  # noqa: E402
    build_eval_sets, evaluate, history_from, training_ratings, validation_split,
)
from personarec.split import load_frozen_split  # noqa: E402

PROC = ROOT / "data" / "processed"
K_GRID = (20, 50, 100, 200)
PRD_ELIGIBLE = {("warm", "all"): 869, ("warm", "seen"): 667, ("cold_k5", "all"): 324, ("cold_k5", "seen"): 274}


def recommender(model: ItemKNN, history: dict, fills: dict):
    def rec(u, excluded, k):
        recs, n_fill = model.recommend(history.get(u, []), excluded, k)
        fills[u] = n_fill
        return recs
    return rec


def main() -> int:
    t0 = time.time()
    ratings = load_ratings_dedup(ROOT / "data" / "raw" / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    catalog = set(ratings["movieId"])

    # ---- 1. pemilihan k: hanya data latih
    vs, tr = validation_split(split)
    es_v = build_eval_sets(vs, tr)["warm"]
    model_v = ItemKNN(max_k=max(K_GRID)).fit(vs.warm_train, catalog)
    hist_v = history_from(vs.warm_train)
    selection = []
    for k in K_GRID:
        fills = {}
        per_user, _ = evaluate(recommender(model_v.set_k(k), hist_v, fills), es_v, "all")
        selection.append({"k": k, "ndcg10": float(per_user["NDCG@10"].mean()), "n_users": len(per_user),
                          "users_with_fill": int(sum(v > 0 for v in fills.values()))})
    best = max(selection, key=lambda r: (r["ndcg10"], -r["k"]))["k"]   # seri -> k terkecil
    print(f"Validasi (T_val = {vs.T}, {len(es_v.eligible_users('all'))} pengguna):")
    for r in selection:
        print(f"  k={r['k']:4d}  NDCG@10 {r['ndcg10']:.4f}  diisi popularity: {r['users_with_fill']}")
    print(f"k terpilih: {best}")

    # ---- 2. fit ulang pada seluruh latih, evaluasi sekali
    train = training_ratings(split)
    model = ItemKNN(max_k=max(K_GRID)).fit(train, catalog).set_k(best)
    pop = Popularity().fit(train, catalog)
    sets = build_eval_sets(split, ratings)
    histories = {"warm": history_from(split.warm_train), "cold_k5": history_from(split.cold_context)}

    results = {}
    for seg in ("warm", "cold_k5"):
        for version in ("all", "seen"):
            fills = {}
            knn_u, recs = evaluate(recommender(model, histories[seg], fills), sets[seg], version)
            pop_u, _ = evaluate(lambda u, ex, k: pop.recommend(ex, k), sets[seg], version)
            n = len(knn_u)
            if n != PRD_ELIGIBLE[(seg, version)] or not knn_u["userid"].equals(pop_u["userid"]):
                print(f"{seg}/{version}: populasi tidak sesuai PRD/popularity. Berhenti.")
                return 1
            idx = M.bootstrap_indices(n)
            results[f"{seg}/{version}"] = {
                "n_users": n,
                "users_with_popularity_fill": int(sum(v > 0 for v in fills.values())),
                "distinct_items_recommended": len({i for r in recs.values() for i in r}),
                "metrics": {m: M.bootstrap_ci(knn_u[m].to_numpy(), idx) for m in M.METRICS},
                "diff_vs_popularity_exploratory": {
                    m: M.paired_bootstrap_diff(knn_u[m].to_numpy(), pop_u[m].to_numpy(), idx)
                    for m in ("NDCG@10", "Recall@10", "HR@10")
                },
            }

    out = {
        "model": "itemknn",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/itemknn.md (19 Des 2026)",
        "validation": {"T_val_epoch": int(vs.T), "n_users": len(es_v.eligible_users("all")),
                       "grid": selection, "selected_k": best},
        "train_rows": int(len(train)), "n_train_items": int(len(model.items_)),
        "cold_k0": "tidak berlaku (tanpa riwayat; tanpa fallback)",
        "bootstrap": {"n": M.N_BOOTSTRAP, "seed": M.BOOTSTRAP_SEED, "level": M.CI_LEVEL,
                      "paired": "indeks resample sama untuk ItemKNN dan popularity"},
        "results": results,
    }
    (PROC / "results_itemknn_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    for key, r in results.items():
        print(f"\n{key} (n={r['n_users']}, diisi popularity: {r['users_with_popularity_fill']}, "
              f"film unik {r['distinct_items_recommended']})")
        for m in ("NDCG@10", "Recall@10", "HR@10", "MAP@10"):
            x = r["metrics"][m]
            print(f"  {m:9s} {x['mean']:.4f}  [{x['ci_low']:.4f}, {x['ci_high']:.4f}]")
        for m, d in r["diff_vs_popularity_exploratory"].items():
            print(f"  Δ{m:8s} {d['mean']:+.4f}  [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  (ItemKNN − popularity)")
    print(f"\nWaktu: {time.time() - t0:.0f} detik")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
