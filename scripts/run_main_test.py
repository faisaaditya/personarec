"""Uji utama PersonaRec: AC11 lalu semua perbandingan eksploratif (docs/main_test.md, 19 Des 2026).

Dijalankan SEKALI. Urutan pengaman sebelum data uji dibaca:
1. hasil atau penanda mulai sudah ada -> berhenti (tidak boleh dijalankan ulang);
2. ``verify_frozen(configs/hybrid_frozen.json)``: file beku ter-commit, working tree bersih,
   62 hash cocok (model, kode, split, embedding);
3. hash input mentah cocok dengan PRD.
Tidak ada penyetelan: model dimuat dari data/processed/hybrid_v6/, generator di-fit ulang pada
seluruh data latih (t < T, pengguna hangat) sesuai butir 8.

Pemakaian: ~/venvs/personarec/bin/python scripts/run_main_test.py
Keluaran (agregat, tanpa userid; data/processed tidak masuk git):
- data/processed/results_main_test_v6.json
- data/processed/main_test_v6.started (penanda; dibuat sebelum data uji dibaca)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import final_eval as F  # noqa: E402
from personarec import hybrid as H  # noqa: E402
from personarec import metrics as M  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
MODEL_DIR = PROC / "hybrid_v6"
MANIFEST = ROOT / "configs" / "hybrid_frozen.json"
OUT = PROC / "results_main_test_v6.json"
STARTED = PROC / "main_test_v6.started"
NAME = {"personality": "hybrid", "placebo": "placebo", "none": "none"}
FAMILY_METRICS = ("NDCG@10", "Recall@10", "HR@10")
COMPARATORS = ("placebo", "none", "popularity")
AC11 = ("k0", "all", "placebo", "NDCG@10")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def summarize(table: pd.DataFrame, idx) -> dict:
    return {m: M.bootstrap_ci(table[m].to_numpy(), idx) for m in table.columns}


def diff(a: pd.Series, b: pd.Series, idx) -> dict:
    if not a.index.equals(b.index):
        raise AssertionError("pengguna tidak sejajar")
    d = a.to_numpy() - b.to_numpy()
    return {**M.paired_bootstrap_diff(a.to_numpy(), b.to_numpy(), idx), "p_boot": F.bootstrap_p(d, idx)}


def main() -> int:
    t0 = time.time()
    # ---- 0. pengaman (sebelum rating atau data uji dibaca)
    if OUT.exists() or STARTED.exists():
        log(f"{OUT.name} atau {STARTED.name} sudah ada: uji tidak boleh dijalankan ulang. Berhenti.")
        return 1
    man = H.verify_frozen(MANIFEST, ROOT)                 # melempar galat jika gagal
    log(f"guard lolos: {len(man['artifact_sha256'])} hash, file beku ter-commit, working tree bersih")
    from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file
    for name in ("personality-data.csv", "ratings.csv", "movies.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            log(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    STARTED.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")

    import lightgbm as lgb

    from personarec.baselines import Popularity
    from personarec.evaluation import build_eval_sets, training_ratings, user_test_dict
    from personarec.quiz import personality_map, placebo_map
    from personarec.split import load_frozen_split

    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    tr = training_ratings(split)
    sets = build_eval_sets(split, ratings)
    catalog = set(ratings["movieId"])
    del ratings
    pers, _ = load_personality(RAW / "personality-data.csv")
    pmap = personality_map(pers, list(split.cold_users) + list(split.warm_users))   # sama dengan validasi
    emb = np.load(PROC / "movie_emb_d13.npy")
    emb_ids = np.load(PROC / "movie_emb_d13_ids.npy")
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "title", "genres"])
    tests = {(seg, v): user_test_dict(sets[F.TEST_SEGMENT[seg]], v) for seg in H.SEGMENTS for v in ("all", "seen")}

    # ---- 1. popularity (fit pada latih) dan cek reproduksi angka uji popularity sebelumnya
    pop = Popularity().fit(tr, catalog)
    recs = {}
    for seg in H.SEGMENTS:
        es = sets[F.TEST_SEGMENT[seg]]
        recs[("popularity", seg, None)] = {u: pop.recommend(es.excluded[u], 10) for u in es.eligible_users("all")}
        F.check_recs(recs[("popularity", seg, None)], es)
    prev = json.loads((PROC / "results_popularity_v6.json").read_text())["results"]
    for seg in H.SEGMENTS:
        for v in ("all", "seen"):
            got = F.metric_table(recs[("popularity", seg, None)], tests[(seg, v)])["NDCG@10"].mean()
            want = prev[f"{F.TEST_SEGMENT[seg]}/{v}"]["metrics"]["NDCG@10"]["mean"]
            if abs(got - want) > 1e-12:
                log(f"popularity {seg}/{v} tidak mereproduksi angka sebelumnya. Berhenti; perlu dijelaskan.")
                return 1
    log("popularity mereproduksi angka uji sebelumnya (6 sel NDCG@10)")

    # ---- 2. kandidat dan ranker beku. Frame hybrid dan tanpa kepribadian tidak bergantung seed;
    #      frame placebo dibuat per seed dengan permutasi seed itu (sama dengan latih).
    gens = H.Generators(emb, emb_ids, movies).fit(tr, catalog, {"personality": pmap,
                                                               "placebo": placebo_map(pmap, H.SEEDS[0])})
    queries = {seg: F.test_queries(sets[F.TEST_SEGMENT[seg]], split, seg) for seg in H.SEGMENTS}
    caches = {seg: {} for seg in H.SEGMENTS}
    fixed = {seg: H.build_groups(gens, queries[seg], seg, ("personality", "none"), cache=caches[seg])
             for seg in H.SEGMENTS}
    quiz_fills = {"quiz": {}, "placebo": {s: {} for s in H.SEEDS}}
    cold = sets["cold_k0"]
    cold_users = cold.eligible_users("all")
    recs[("quiz", "cold", None)] = {}
    for u in cold_users:
        recs[("quiz", "cold", None)][u], quiz_fills["quiz"][u] = gens.quiz["personality"].recommend(
            pmap[u], cold.excluded[u], 10)
    F.check_recs(recs[("quiz", "cold", None)], cold)
    for seed in H.SEEDS:
        if seed != H.SEEDS[0]:
            gens.set_placebo(tr, catalog, placebo_map(pmap, seed))
        recs[("quiz_placebo", "cold", seed)] = {}
        for u in cold_users:
            recs[("quiz_placebo", "cold", seed)][u], quiz_fills["placebo"][seed][u] = gens.quiz["placebo"].recommend(
                gens.pmaps["placebo"][u], cold.excluded[u], 10)
        F.check_recs(recs[("quiz_placebo", "cold", seed)], cold)
        for seg in H.SEGMENTS:
            frames = {**fixed[seg], **H.build_groups(gens, queries[seg], seg, ("placebo",), cache=caches[seg])}
            for mode in H.MODES:
                b = lgb.Booster(model_file=str(MODEL_DIR / f"ranker_{seg}_{mode}_{seed}.txt"))
                r = H.rank(frames[mode], b, H.features(seg, mode))
                F.check_recs(r, sets[F.TEST_SEGMENT[seg]])
                recs[(NAME[mode], seg, seed)] = r
        log(f"seed {seed} selesai ({time.time() - t0:.0f} detik)")

    def table(model, seg, test):
        if model == "popularity":
            return F.metric_table(recs[(model, seg, None)], test)
        return F.mean_over_seeds([F.metric_table(recs[(model, seg, s)], test) for s in H.SEEDS])

    # ---- 3. AC11 dan 18 sel (3 pembanding x 3 segmen x 2 versi), metrik NDCG/Recall/HR
    main_results, family, per_seed = {}, {}, {}
    for seg in H.SEGMENTS:
        for v in ("all", "seen"):
            tb = {m: table(m, seg, tests[(seg, v)]) for m in ("hybrid",) + COMPARATORS}
            idx = M.bootstrap_indices(len(tb["hybrid"]))
            cell = {"n_users": int(len(tb["hybrid"])), "metrics": {m: summarize(t, idx) for m, t in tb.items()},
                    "diff": {}}
            for c in COMPARATORS:
                for met in FAMILY_METRICS:
                    d = diff(tb["hybrid"][met], tb[c][met], idx)
                    cell["diff"].setdefault(f"hybrid-{c}", {})[met] = d
                    if (seg, v, c, met) != AC11:
                        family[f"{seg}/{v}/hybrid-{c}/{met}"] = d
            main_results[f"{seg}/{v}"] = cell
            per_seed[f"{seg}/{v}"] = {
                NAME[mo]: [float(F.metric_table(recs[(NAME[mo], seg, s)], tests[(seg, v)])["NDCG@10"].mean())
                           for s in H.SEEDS] for mo in H.MODES}
    ac11 = main_results["k0/all"]["diff"]["hybrid-placebo"]["NDCG@10"]
    ac11_pass = bool(ac11["ci_low"] > 0)

    # ---- 4. sensitivitas PRD: baris uji cold start sebelum dan sesudah T (semua item, NDCG@10)
    parts = {}
    for seg in ("k0", "k5"):
        for part, test in F.tests_by_part(sets[F.TEST_SEGMENT[seg]], split.T, "all").items():
            tb = {m: table(m, seg, test) for m in ("hybrid", "placebo", "popularity")}
            idx = M.bootstrap_indices(len(tb["hybrid"]))
            cell = {"n_users": int(len(tb["hybrid"])),
                    "metrics": {m: M.bootstrap_ci(t["NDCG@10"].to_numpy(), idx) for m, t in tb.items()},
                    "diff": {}}
            for c in ("popularity", "placebo"):
                d = diff(tb["hybrid"]["NDCG@10"], tb[c]["NDCG@10"], idx)
                cell["diff"][f"hybrid-{c}"] = d
                family[f"{seg}/all/{part}/hybrid-{c}/NDCG@10"] = d
            parts[f"{seg}/{part}"] = cell

    # ---- 5. generator kuis pada uji cold start (evaluasi yang ditunda dari langkah kuis)
    quiz = {}
    for v in ("all", "seen"):
        test = tests[("k0", v)]
        tb = {"quiz": F.metric_table(recs[("quiz", "cold", None)], test),
              "placebo": F.mean_over_seeds([F.metric_table(recs[("quiz_placebo", "cold", s)], test) for s in H.SEEDS]),
              "popularity": F.metric_table(recs[("popularity", "k0", None)], test)}
        idx = M.bootstrap_indices(len(tb["quiz"]))
        cell = {"n_users": int(len(tb["quiz"])), "metrics": {m: summarize(t, idx) for m, t in tb.items()}, "diff": {}}
        for c in ("placebo", "popularity"):
            for met in FAMILY_METRICS:
                d = diff(tb["quiz"][met], tb[c][met], idx)
                cell["diff"].setdefault(f"quiz-{c}", {})[met] = d
                family[f"quizgen/cold/{v}/quiz-{c}/{met}"] = d
        quiz[v] = cell
    fills = {"quiz_users_with_fill": int(sum(x > 0 for x in quiz_fills["quiz"].values())),
             "placebo_users_with_fill_per_seed": [int(sum(x > 0 for x in quiz_fills["placebo"][s].values()))
                                                  for s in H.SEEDS]}

    # ---- 6. Holm atas semua interval eksploratif (satu keluarga)
    adj = F.holm_adjust({k: d["p_boot"] for k, d in family.items()})
    for k, d in family.items():
        d["p_holm"] = adj[k]

    # ---- 7. recall kandidat di uji (AC6; kepribadian asli, semua item)
    cand_recall = {seg: F.candidate_recall(fixed[seg]["personality"], tests[(seg, "all")],
                                           H.segment_sources(seg, "personality")) for seg in H.SEGMENTS}

    out = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/main_test.md, docs/hybrid.md (19 Des 2026)",
        "frozen_manifest_sha256": H.sha256_path(MANIFEST),
        "test_data_used": True, "run_once": True,
        "bootstrap": {"n": M.N_BOOTSTRAP, "seed": M.BOOTSTRAP_SEED, "level": M.CI_LEVEL},
        "seeds": list(H.SEEDS),
        "AC11": {**ac11, "criterion": "ci_low > 0", "pass": ac11_pass,
                 "per_seed_ndcg10": {k: per_seed["k0/all"][k] for k in ("hybrid", "placebo")}},
        "main": main_results, "per_seed_ndcg10": per_seed,
        "cold_before_after_T": parts, "quiz_generator_cold": {**quiz, "fills": fills},
        "holm_family": {"n": len(family), "members": sorted(family)},
        "candidate_recall_test": cand_recall,
        "runtime_seconds": round(time.time() - t0),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # ---- 8. laporan: AC11 dulu, lalu eksploratif
    print("\n=== AC11 (uji utama): hybrid - placebo, cold start K = 0, semua item, NDCG@10 ===")
    print(f"n = {main_results['k0/all']['n_users']}; selisih {ac11['mean']:+.4f} "
          f"[{ac11['ci_low']:+.4f}, {ac11['ci_high']:+.4f}] -> {'LULUS' if ac11_pass else 'TIDAK LULUS'} (interval di atas 0)")
    print("\n=== Eksploratif (Holm atas %d interval) ===" % len(family))
    for key, cell in main_results.items():
        ms = cell["metrics"]
        print(f"{key} (n={cell['n_users']}): " + ", ".join(f"{m} {ms[m]['NDCG@10']['mean']:.4f}" for m in ms))
        for c, dd in cell["diff"].items():
            for met, d in dd.items():
                ph = "AC11" if (key, c, met) == ("k0/all", "hybrid-placebo", "NDCG@10") else f"p_Holm {d['p_holm']:.3f}"
                print(f"   Δ{c:18s} {met:9s} {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  {ph}")
    for key, cell in parts.items():
        print(f"cold {key} (n={cell['n_users']}): " + ", ".join(f"{m} {x['mean']:.4f}" for m, x in cell["metrics"].items()))
        for c, d in cell["diff"].items():
            print(f"   Δ{c:18s} {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  p_Holm {d['p_holm']:.3f}")
    for v, cell in quiz.items():
        print(f"generator kuis cold/{v} (n={cell['n_users']}): "
              + ", ".join(f"{m} {x['NDCG@10']['mean']:.4f}" for m, x in cell["metrics"].items()))
        for c, dd in cell["diff"].items():
            for met, d in dd.items():
                print(f"   Δ{c:18s} {met:9s} {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  p_Holm {d['p_holm']:.3f}")
    print(f"pengisi popularity generator kuis: {fills}")
    print(f"recall kandidat uji: { {s: {k: round(x, 3) for k, x in r.items()} for s, r in cand_recall.items()} }")
    log(f"selesai; hasil di {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
