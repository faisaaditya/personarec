"""AC10: kehilangan NDCG@10 cold start akibat pembulatan kuis 3 (dan 5) tingkat (docs/ac10.md, 20 Des 2026).

Dijalankan SEKALI. Pengaman sebelum data dibaca: hasil atau penanda sudah ada -> berhenti;
``verify_frozen(configs/hybrid_frozen.json)`` (ter-commit, working tree bersih, 62 hash); hash input
mentah; hasil uji utama harus ada (untuk cek reproduksi angka kontinu).
Tidak ada pelatihan atau penyetelan: ranker K = 0 beku (5 seed) dan generator yang di-fit ulang pada
data latih, persis seperti uji utama. Hanya vektor sifat pengguna cold start yang dibulatkan.

Pemakaian: ~/venvs/personarec/bin/python scripts/run_ac10.py
Keluaran (agregat, tanpa userid): data/processed/results_ac10_v6.json, penanda data/processed/ac10_v6.started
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
from personarec import quiz_levels as QL  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
MODEL_DIR = PROC / "hybrid_v6"
MANIFEST = ROOT / "configs" / "hybrid_frozen.json"
MAIN_RESULTS = PROC / "results_main_test_v6.json"
OUT = PROC / "results_ac10_v6.json"
STARTED = PROC / "ac10_v6.started"
REL_LOSS_THRESHOLD = 0.10        # keputusan Faisa 20 Des 2026, ditetapkan sebelum run
SEG = "k0"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def decide(loss: dict, continuous_mean: float) -> dict:
    """Aturan butir 6: pindah ke 5 tingkat jika kehilangan >= 10% NDCG@10 kontinu DAN ci_low > 0."""
    rel = loss["mean"] / continuous_mean if continuous_mean > 0 else float("nan")
    big = bool(loss["mean"] >= REL_LOSS_THRESHOLD * continuous_mean and loss["ci_low"] > 0)
    return {"relative_loss": rel, "large_loss": big, "decision": "pindah ke 5 tingkat" if big else "tetap 3 tingkat"}


def overlap(a: dict, b: dict) -> float:
    """Rata-rata porsi film top-10 yang sama antara dua daftar per pengguna."""
    return float(np.mean([len(set(a[u]) & set(b[u])) / 10 for u in a]))


def main() -> int:
    t0 = time.time()
    if OUT.exists() or STARTED.exists():
        log(f"{OUT.name} atau {STARTED.name} sudah ada: AC10 tidak boleh dijalankan ulang. Berhenti.")
        return 1
    man = H.verify_frozen(MANIFEST, ROOT)
    log(f"guard lolos: {len(man['artifact_sha256'])} hash, file beku ter-commit, working tree bersih")
    if not MAIN_RESULTS.exists():
        log("hasil uji utama tidak ada; angka kontinu tidak bisa dicek. Berhenti.")
        return 1
    from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file
    for name in ("personality-data.csv", "ratings.csv", "movies.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            log(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    STARTED.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")

    import lightgbm as lgb

    from personarec.evaluation import build_eval_sets, training_ratings, user_test_dict
    from personarec.quiz import personality_map
    from personarec.split import load_frozen_split

    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    tr = training_ratings(split)
    sets = build_eval_sets(split, ratings)
    catalog = set(ratings["movieId"])
    del ratings
    pers, _ = load_personality(RAW / "personality-data.csv")
    pmap = personality_map(pers, list(split.cold_users) + list(split.warm_users))
    train_users = sorted(tr["userid"].unique())
    X = np.vstack([pmap[u] for u in train_users])
    levels = {n: QL.fit_levels(X, n) for n in (3, 5)}
    maps = {"continuous": pmap, **{f"r{n}": QL.rounded_map(pmap, split.cold_users, lv) for n, lv in levels.items()}}
    emb = np.load(PROC / "movie_emb_d13.npy")
    emb_ids = np.load(PROC / "movie_emb_d13_ids.npy")
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "title", "genres"])

    cold = sets["cold_k0"]
    tests = user_test_dict(cold, "all")
    queries = F.test_queries(cold, split, SEG)
    gens = H.Generators(emb, emb_ids, movies).fit(tr, catalog, {"personality": pmap})
    boosters = {s: lgb.Booster(model_file=str(MODEL_DIR / f"ranker_{SEG}_personality_{s}.txt")) for s in H.SEEDS}
    cols = H.features(SEG, "personality")
    cache, hyb, quiz, recs = {}, {}, {}, {}
    for name, pm in maps.items():
        gens.pmaps = {"personality": pm}          # tetangga dan z-score tetap dari skor kontinu pengguna latih
        frame = H.build_groups(gens, queries, SEG, ("personality",), cache=cache)["personality"]
        per_seed = []
        for s in H.SEEDS:
            r = H.rank(frame, boosters[s], cols)
            F.check_recs(r, cold)
            recs[(name, s)] = r
            per_seed.append(F.metric_table(r, tests))
        hyb[name] = F.mean_over_seeds(per_seed)
        q = {u: gens.quiz["personality"].recommend(pm[u], cold.excluded[u], 10)[0] for u in cold.eligible_users("all")}
        F.check_recs(q, cold)
        recs[(name, "quiz")] = q
        quiz[name] = F.metric_table(q, tests)
        log(f"{name} selesai ({time.time() - t0:.0f} detik)")

    main = json.loads(MAIN_RESULTS.read_text())
    want_h = main["main"]["k0/all"]["metrics"]["hybrid"]["NDCG@10"]["mean"]
    want_q = main["quiz_generator_cold"]["all"]["metrics"]["quiz"]["NDCG@10"]["mean"]
    got_h, got_q = hyb["continuous"]["NDCG@10"].mean(), quiz["continuous"]["NDCG@10"].mean()
    if abs(got_h - want_h) > 1e-12 or abs(got_q - want_q) > 1e-12:
        log("angka kontinu tidak mereproduksi uji utama. Berhenti; perlu dijelaskan.")
        return 1
    log("angka kontinu mereproduksi uji utama (hybrid K = 0 dan generator kuis)")

    idx = M.bootstrap_indices(len(tests))
    out_models = {}
    for label, tb in (("hybrid_k0", hyb), ("quiz_generator", quiz)):
        cont = tb["continuous"]
        cell = {"metrics": {n: {m: M.bootstrap_ci(t[m].to_numpy(), idx) for m in ("NDCG@10", "Recall@10", "HR@10")}
                            for n, t in tb.items()}, "loss": {}}
        for n in ("r3", "r5"):
            loss = M.paired_bootstrap_diff(cont["NDCG@10"].to_numpy(), tb[n]["NDCG@10"].to_numpy(), idx)
            cell["loss"][n] = {**loss, **decide(loss, float(cont["NDCG@10"].mean()))}
        out_models[label] = cell
    primary = out_models["hybrid_k0"]["loss"]["r3"]
    profiles = {n: len({tuple(levels[n].level(pmap[u])) for u in split.cold_users}) for n in (3, 5)}
    out = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/ac10.md (20 Des 2026)",
        "frozen_manifest_sha256": H.sha256_path(MANIFEST),
        "test_data_used": True, "run_once": True, "exploratory": True,
        "n_users": len(tests), "n_train_users_for_levels": len(train_users),
        "rule": {"relative_loss_threshold": REL_LOSS_THRESHOLD, "ci_low_above_zero": True,
                 "applies_to": "hybrid_k0, continuous - r3, NDCG@10"},
        "AC10": {**primary, "continuous_ndcg10": float(hyb["continuous"]["NDCG@10"].mean())},
        "models": out_models,
        "levels": {f"{n}_levels": lv.summary() for n, lv in levels.items()},
        "distinct_profiles_cold_users": profiles,
        "top10_overlap_with_continuous": {
            "hybrid_k0": {n: float(np.mean([overlap(recs[("continuous", s)], recs[(n, s)]) for s in H.SEEDS]))
                          for n in ("r3", "r5")},
            "quiz_generator": {n: overlap(recs[("continuous", "quiz")], recs[(n, "quiz")]) for n in ("r3", "r5")}},
        "runtime_seconds": round(time.time() - t0),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== AC10: hybrid K = 0, NDCG@10 kontinu - 3 tingkat (semua item, n = %d) ===" % len(tests))
    print(f"kontinu {out['AC10']['continuous_ndcg10']:.4f}; kehilangan {primary['mean']:+.4f} "
          f"[{primary['ci_low']:+.4f}, {primary['ci_high']:+.4f}] ({primary['relative_loss']:+.1%}) -> {primary['decision']}")
    for label, cell in out_models.items():
        print(f"{label}: " + ", ".join(f"{n} {x['NDCG@10']['mean']:.4f}" for n, x in cell["metrics"].items()))
        for n, d in cell["loss"].items():
            print(f"   kehilangan {n}: {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] ({d['relative_loss']:+.1%})")
    print(f"profil berbeda di antara pengguna cold start: {profiles}")
    print(f"overlap top-10 dengan kontinu: {out['top10_overlap_with_continuous']}")
    log(f"selesai; hasil di {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
