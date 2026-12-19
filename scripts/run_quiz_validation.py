"""Generator kuis: pilih k lewat validasi pseudo-cold di dalam data latih (docs/quiz_candidates.md).

Data uji TIDAK disentuh (evaluasi uji ditunda sampai hybrid dibekukan, melindungi AC11).
Pemakaian: ~/venvs/personarec/bin/python scripts/run_quiz_validation.py
Keluaran: data/processed/results_quiz_validation_v6.json (agregat; tidak masuk git).
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import metrics as M  # noqa: E402
from personarec import quiz as Q  # noqa: E402
from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file  # noqa: E402
from personarec.evaluation import build_eval_sets, evaluate  # noqa: E402
from personarec.split import load_frozen_split  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
PLACEBO_SEED = 42


def recommender(model, pmap, fills):
    def rec(u, excluded, k):
        recs, n_fill = model.recommend(pmap[u], excluded, k)
        fills[u] = n_fill
        return recs
    return rec


def main() -> int:
    t0 = time.time()
    for name in ("personality-data.csv", "ratings.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            print(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    pers, _ = load_personality(RAW / "personality-data.csv")
    catalog = set(ratings["movieId"])

    vs, tr, enough = Q.pseudo_cold_split(split)
    if (tr["t"] >= split.T).any() or set(tr["userid"]) & set(split.cold_users):
        print("data validasi memuat rating >= T atau pengguna cold start. Berhenti.")
        return 1
    es_all = build_eval_sets(vs, tr)["cold_k0"]
    es = dataclasses.replace(es_all, test=es_all.test[es_all.test["userid"].isin(enough)])
    n_pseudo = len(vs.cold_users)
    print(f"Pseudo-cold: {n_pseudo}; ≥ 15 rating latih: {len(enough)}; "
          f"eligible semua item: {len(es.eligible_users('all'))}, item terlihat: {len(es.eligible_users('seen'))}; "
          f"kumpulan tetangga: {len(vs.warm_users)}")

    all_users = list(split.cold_users) + list(split.warm_users)            # 1.819 eligible
    pmap = Q.personality_map(pers, all_users)
    pl_map = Q.placebo_map(pmap, PLACEBO_SEED)

    model = Q.PersonalityKNN().fit(vs.warm_train, pmap, catalog)
    selection = []
    for k in Q.K_GRID:
        fills = {}
        per_user, _ = evaluate(recommender(model.set_k(k), pmap, fills), es, "all")
        selection.append({"k": k, "ndcg10": float(per_user["NDCG@10"].mean()), "n_users": len(per_user),
                          "users_with_fill": int(sum(v > 0 for v in fills.values()))})
    best = max(selection, key=lambda r: (r["ndcg10"], -r["k"]))["k"]
    print("Validasi (NDCG@10, semua item):")
    for r in selection:
        print(f"  k={r['k']:4d}  {r['ndcg10']:.4f}  diisi popularity: {r['users_with_fill']}")
    print(f"k terpilih: {best}")

    model.set_k(best)
    placebo = Q.PersonalityKNN(k=best).fit(vs.warm_train, pl_map, catalog)
    pop = model.popularity_
    results = {}
    for version in ("all", "seen"):
        fq, fp = {}, {}
        q_u, q_recs = evaluate(recommender(model, pmap, fq), es, version)
        p_u, _ = evaluate(recommender(placebo, pl_map, fp), es, version)
        o_u, _ = evaluate(lambda u, ex, k: pop.recommend(ex, k), es, version)
        assert q_u["userid"].equals(p_u["userid"]) and q_u["userid"].equals(o_u["userid"])
        idx = M.bootstrap_indices(len(q_u))
        results[version] = {
            "n_users": len(q_u),
            "users_with_fill": {"quiz": int(sum(v > 0 for v in fq.values())),
                                "placebo": int(sum(v > 0 for v in fp.values()))},
            "distinct_items": len({i for r in q_recs.values() for i in r}),
            "metrics": {name: {m: M.bootstrap_ci(u[m].to_numpy(), idx) for m in ("NDCG@10", "Recall@10", "HR@10", "MAP@10")}
                        for name, u in (("quiz", q_u), ("placebo", p_u), ("popularity", o_u))},
            "diff_exploratory": {
                f"quiz-{name}": {m: M.paired_bootstrap_diff(q_u[m].to_numpy(), u[m].to_numpy(), idx)
                                 for m in ("NDCG@10", "Recall@10", "HR@10")}
                for name, u in (("placebo", p_u), ("popularity", o_u))},
        }

    out = {
        "model": "quiz_personality_knn",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/quiz_candidates.md (19 Des 2026)",
        "test_data_used": False,
        "pseudo_cold": {"n": n_pseudo, "with_15_train_ratings": len(enough), "pool_users": len(vs.warm_users),
                        "seed": 42, "fraction": 0.2},
        "grid": selection, "selected_k": best, "placebo_seed": PLACEBO_SEED,
        "bootstrap": {"n": M.N_BOOTSTRAP, "seed": M.BOOTSTRAP_SEED},
        "results": results,
    }
    (PROC / "results_quiz_validation_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    for version, r in results.items():
        print(f"\nValidasi pseudo-cold, {version} (n={r['n_users']}, diisi popularity: {r['users_with_fill']}, "
              f"film unik kuis {r['distinct_items']})")
        for name, ms in r["metrics"].items():
            x = ms["NDCG@10"]
            print(f"  {name:10s} NDCG@10 {x['mean']:.4f} [{x['ci_low']:.4f}, {x['ci_high']:.4f}]  "
                  f"Recall@10 {ms['Recall@10']['mean']:.4f}  HR@10 {ms['HR@10']['mean']:.4f}")
        for key, dd in r["diff_exploratory"].items():
            for m, d in dd.items():
                print(f"  Δ{m:9s} {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  ({key})")
    print(f"\nWaktu: {time.time() - t0:.0f} detik")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
