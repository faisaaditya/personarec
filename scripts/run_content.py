"""Kandidat konten (embedding D13): pilih N lewat validasi di data latih, lalu uji sekali.

Keputusan: docs/content_candidates.md (19 Des 2026). Hasil eksploratif.
Pemakaian: ~/venvs/personarec/bin/python scripts/run_content.py
Keluaran: data/processed/results_content_v6.json (tidak masuk git; angka agregat).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import metrics as M  # noqa: E402
from personarec.baselines import ItemKNN, Popularity  # noqa: E402
from personarec.content import ContentRecommender  # noqa: E402
from personarec.data import load_ratings_dedup  # noqa: E402
from personarec.evaluation import (  # noqa: E402
    build_eval_sets, evaluate, history_from, training_ratings, validation_split,
)
from personarec.split import load_frozen_split  # noqa: E402

PROC = ROOT / "data" / "processed"
N_GRID = (5, 20, 50, None)                 # None = semua film riwayat
ITEMKNN_K = 20                             # keputusan 19 Des 2026 (docs/itemknn.md)
PRD_ELIGIBLE = {("warm", "all"): 869, ("warm", "seen"): 667, ("cold_k5", "all"): 324, ("cold_k5", "seen"): 274}


def label(n):
    return "semua" if n is None else str(n)


def recommender(model, history: dict, fills: dict):
    def rec(u, excluded, k):
        recs, n_fill = model.recommend(history.get(u, []), excluded, k)
        fills[u] = n_fill
        return recs
    return rec


def check_ties(model: ContentRecommender) -> dict:
    """Film dengan embedding identik harus mendapat skor identik (agar seri dipecah movieId)."""
    _, inv, cnt = np.unique(model.emb_, axis=0, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):
        p = model.emb_[rng.integers(len(model.ids_))]
        s = np.einsum("ij,j->i", model.emb_, p)   # sama dengan ContentRecommender
        spread = np.zeros(len(cnt))
        np.maximum.at(spread, inv, s)
        lo = np.full(len(cnt), np.inf)
        np.minimum.at(lo, inv, s)
        worst = max(worst, float((spread - lo).max()))
    return {"distinct_vectors": int(len(cnt)), "max_score_spread_identical_vectors": worst}


def main() -> int:
    t0 = time.time()
    meta = json.loads((PROC / "movie_emb_d13_meta.json").read_text(encoding="utf-8"))
    emb = np.load(PROC / "movie_emb_d13.npy")
    ids = np.load(PROC / "movie_emb_d13_ids.npy")
    ratings = load_ratings_dedup(ROOT / "data" / "raw" / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    if meta["T_epoch_seconds"] != split.T:
        print("T embedding tidak sama dengan T split. Berhenti.")
        return 1
    catalog = set(ratings["movieId"])

    # ---- 1. pemilihan N: hanya data latih
    vs, tr = validation_split(split)
    es_v = build_eval_sets(vs, tr)["warm"]
    model_v = ContentRecommender(emb, ids).fit(vs.warm_train, catalog)
    ties = check_ties(model_v)
    if ties["max_score_spread_identical_vectors"] != 0.0:
        print(f"Skor film berembedding identik tidak sama: {ties}. Berhenti.")
        return 1
    hist_v = history_from(vs.warm_train)
    selection = []
    for n in N_GRID:
        fills = {}
        per_user, _ = evaluate(recommender(model_v.set_n_history(n), hist_v, fills), es_v, "all")
        selection.append({"n_history": label(n), "ndcg10": float(per_user["NDCG@10"].mean()),
                          "n_users": len(per_user),
                          "users_with_fill": int(sum(v > 0 for v in fills.values())),
                          "users_without_profile": int(sum(v == 10 for v in fills.values()))})
    # seri -> N terkecil ("semua" dianggap terbesar)
    order = {label(n): (i, n) for i, n in enumerate(N_GRID)}
    best_row = max(selection, key=lambda r: (r["ndcg10"], -order[r["n_history"]][0]))
    best = order[best_row["n_history"]][1]
    print(f"Validasi (T_val = {vs.T}, {len(es_v.eligible_users('all'))} pengguna):")
    for r in selection:
        print(f"  N={r['n_history']:>5s}  NDCG@10 {r['ndcg10']:.4f}  diisi popularity: {r['users_with_fill']}"
              f"  tanpa profil: {r['users_without_profile']}")
    print(f"N terpilih: {label(best)}")

    # ---- 2. model akhir (embedding tetap; pengisi popularity dari seluruh latih), uji sekali
    train = training_ratings(split)
    model = ContentRecommender(emb, ids, n_history=best).fit(train, catalog)
    pop = Popularity().fit(train, catalog)
    knn = ItemKNN(max_k=ITEMKNN_K).fit(train, catalog).set_k(ITEMKNN_K)
    sets = build_eval_sets(split, ratings)
    histories = {"warm": history_from(split.warm_train), "cold_k5": history_from(split.cold_context)}
    seen = sets["warm"].seen_items

    results = {}
    for seg in ("warm", "cold_k5"):
        for version in ("all", "seen"):
            fills = {}
            cb_u, recs = evaluate(recommender(model, histories[seg], fills), sets[seg], version)
            pop_u, _ = evaluate(lambda u, ex, k: pop.recommend(ex, k), sets[seg], version)
            knn_u, _ = evaluate(recommender(knn, histories[seg], {}), sets[seg], version)
            n = len(cb_u)
            if (n != PRD_ELIGIBLE[(seg, version)] or not cb_u["userid"].equals(pop_u["userid"])
                    or not cb_u["userid"].equals(knn_u["userid"])):
                print(f"{seg}/{version}: populasi tidak sesuai PRD/pembanding. Berhenti.")
                return 1
            idx = M.bootstrap_indices(n)
            all_recs = [i for r in recs.values() for i in r]
            diffs = lambda other: {m: M.paired_bootstrap_diff(cb_u[m].to_numpy(), other[m].to_numpy(), idx)
                                   for m in ("NDCG@10", "Recall@10", "HR@10")}
            results[f"{seg}/{version}"] = {
                "n_users": n,
                "users_with_popularity_fill": int(sum(v > 0 for v in fills.values())),
                "users_without_profile": int(sum(v == 10 for v in fills.values())),
                "distinct_items_recommended": len(set(all_recs)),
                "share_recs_not_in_train": float(np.mean([i not in seen for i in all_recs])),
                "metrics": {m: M.bootstrap_ci(cb_u[m].to_numpy(), idx) for m in M.METRICS},
                "reference_means": {"popularity_ndcg10": float(pop_u["NDCG@10"].mean()),
                                    "itemknn_ndcg10": float(knn_u["NDCG@10"].mean())},
                "diff_vs_popularity_exploratory": diffs(pop_u),
                "diff_vs_itemknn_exploratory": diffs(knn_u),
            }

    out = {
        "model": "content_d13",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/content_candidates.md (19 Des 2026)",
        "embedding": {"model": meta["model"], "revision": meta["revision"], "n_items": int(len(ids))},
        "tie_check": ties,
        "validation": {"T_val_epoch": int(vs.T), "n_users": len(es_v.eligible_users("all")),
                       "grid": selection, "selected_n_history": label(best)},
        "train_rows": int(len(train)), "itemknn_k": ITEMKNN_K,
        "cold_k0": "tidak berlaku (nanti dari profil kuis)",
        "bootstrap": {"n": M.N_BOOTSTRAP, "seed": M.BOOTSTRAP_SEED, "level": M.CI_LEVEL,
                      "paired": "indeks resample sama untuk konten, popularity, dan ItemKNN"},
        "results": results,
    }
    (PROC / "results_content_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    for key, r in results.items():
        print(f"\n{key} (n={r['n_users']}, diisi popularity: {r['users_with_popularity_fill']}, "
              f"tanpa profil: {r['users_without_profile']}, film unik {r['distinct_items_recommended']}, "
              f"rekomendasi di luar latih {r['share_recs_not_in_train']:.1%})")
        for m in ("NDCG@10", "Recall@10", "HR@10", "MAP@10"):
            x = r["metrics"][m]
            print(f"  {m:9s} {x['mean']:.4f}  [{x['ci_low']:.4f}, {x['ci_high']:.4f}]")
        for name in ("popularity", "itemknn"):
            for m, d in r[f"diff_vs_{name}_exploratory"].items():
                print(f"  Δ{m:8s} {d['mean']:+.4f}  [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  (konten − {name})")
    print(f"\nWaktu: {time.time() - t0:.0f} detik")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
