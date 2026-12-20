"""AC3: hybrid vs ItemKNN dan SASRec pada pengguna hangat (docs/ac3.md, 20 Des 2026).

Dijalankan SEKALI. Pengaman sebelum data dibaca: hasil atau penanda sudah ada -> berhenti;
``verify_frozen`` (ter-commit, working tree bersih, 62 hash); hash input mentah; hasil uji utama dan
ItemKNN harus ada (cek reproduksi 0,0190 dan 0,0209).
SASRec: epoch per seed dipilih di validasi ItemKNN (t < T_val), lalu dilatih ulang pada semua t < T.

Pemakaian (proses terpisah):
  setsid nohup ~/venvs/personarec/bin/python scripts/run_ac3.py > <log> 2>&1 < /dev/null &
Keluaran (agregat, tanpa userid): data/processed/results_ac3_v6.json, penanda data/processed/ac3_v6.started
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
from personarec import sasrec as S  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
MODEL_DIR = PROC / "hybrid_v6"
MANIFEST = ROOT / "configs" / "hybrid_frozen.json"
MAIN_RESULTS, KNN_RESULTS = PROC / "results_main_test_v6.json", PROC / "results_itemknn_v6.json"
OUT = PROC / "results_ac3_v6.json"
STARTED = PROC / "ac3_v6.started"
SEEDS = (42, 43, 44, 45, 46)
VERSIONS = ("all", "seen")
INFO_METRICS = ("NDCG@10", "Recall@10", "HR@10", "MAP@10")
AC8_LIMIT = 0.80


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verdict(d: dict) -> str:
    """Aturan butir 6: lebih baik hanya jika ci_low > 0 dan p_Holm < 0,05."""
    return "hybrid lebih baik" if (d["ci_low"] > 0 and d["p_holm"] < 0.05) else "tidak terbukti lebih baik"


def main() -> int:
    t0 = time.time()
    if OUT.exists() or STARTED.exists():
        log(f"{OUT.name} atau {STARTED.name} sudah ada: AC3 tidak boleh dijalankan ulang. Berhenti.")
        return 1
    man = H.verify_frozen(MANIFEST, ROOT)
    log(f"guard lolos: {len(man['artifact_sha256'])} hash, file beku ter-commit, working tree bersih")
    if not (MAIN_RESULTS.exists() and KNN_RESULTS.exists()):
        log("hasil uji utama atau ItemKNN tidak ada; reproduksi tidak bisa dicek. Berhenti.")
        return 1
    from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file
    for name in ("personality-data.csv", "ratings.csv", "movies.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            log(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    import torch
    if not torch.cuda.is_available():
        log("CUDA tidak tersedia. Berhenti.")
        return 1
    STARTED.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")

    import lightgbm as lgb

    from personarec.baselines import ItemKNN, Popularity
    from personarec.evaluation import (build_eval_sets, history_from, training_ratings, user_test_dict,
                                       validation_split)
    from personarec.quiz import personality_map
    from personarec.split import load_frozen_split

    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    tr = training_ratings(split)
    sets = build_eval_sets(split, ratings)
    catalog = set(ratings["movieId"])
    del ratings
    warm = sets["warm"]
    users = warm.eligible_users("all")
    tests = {v: user_test_dict(warm, v) for v in VERSIONS}
    hist = history_from(split.warm_train)

    # ---- 1. reproduksi hybrid hangat dan ItemKNN (sebelum SASRec dilatih)
    pers, _ = load_personality(RAW / "personality-data.csv")
    pmap = personality_map(pers, list(split.cold_users) + list(split.warm_users))
    emb, emb_ids = np.load(PROC / "movie_emb_d13.npy"), np.load(PROC / "movie_emb_d13_ids.npy")
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "title", "genres"])
    gens = H.Generators(emb, emb_ids, movies).fit(tr, catalog, {"personality": pmap})
    frame = H.build_groups(gens, F.test_queries(warm, split, "warm"), "warm", ("personality",))["personality"]
    cols = H.features("warm", "personality")
    recs = {}
    for s in SEEDS:
        r = H.rank(frame, lgb.Booster(model_file=str(MODEL_DIR / f"ranker_warm_personality_{s}.txt")), cols)
        F.check_recs(r, warm)
        recs[("hybrid", s)] = r
    knn = ItemKNN(max_k=200).fit(tr, catalog).set_k(20)
    recs[("itemknn", None)] = {u: knn.recommend(hist.get(u, []), warm.excluded[u], 10)[0] for u in users}
    pop = Popularity().fit(tr, catalog)
    recs[("popularity", None)] = {u: pop.recommend(warm.excluded[u], 10) for u in users}
    del gens, frame

    def table(model, v):
        if model in ("itemknn", "popularity"):
            return F.metric_table(recs[(model, None)], tests[v])
        return F.mean_over_seeds([F.metric_table(recs[(model, s)], tests[v]) for s in SEEDS])

    want_h = json.loads(MAIN_RESULTS.read_text())["main"]["warm/all"]["metrics"]["hybrid"]["NDCG@10"]["mean"]
    want_k = json.loads(KNN_RESULTS.read_text())["results"]["warm/all"]["metrics"]["NDCG@10"]["mean"]
    got_h, got_k = table("hybrid", "all")["NDCG@10"].mean(), table("itemknn", "all")["NDCG@10"].mean()
    if abs(got_h - want_h) > 1e-12 or abs(got_k - want_k) > 1e-12:
        log(f"reproduksi gagal (hybrid {got_h:.6f} vs {want_h:.6f}, ItemKNN {got_k:.6f} vs {want_k:.6f}). Berhenti.")
        return 1
    log("hybrid hangat dan ItemKNN mereproduksi angka sebelumnya")

    # ---- 2. SASRec: epoch per seed di validasi (t < T_val), lalu latih ulang pada t < T
    vs, _ = validation_split(split)
    es_v = build_eval_sets(vs, tr)["warm"]
    v_tests = user_test_dict(es_v, "all")
    v_hist = history_from(vs.warm_train)
    v_hist = {u: v_hist.get(u, []) for u in v_tests}
    dev = "cuda"
    torch.cuda.empty_cache()
    free0, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    min_free = free0
    stops, best_epochs = {}, {}
    for s in SEEDS:
        stop = S.EarlyStop()

        def on_epoch(ep, model, vocab, stop=stop):
            r = S.recommend_all(model, v_hist, es_v.excluded, vocab, dev)
            return stop.update(ep, float(F.metric_table(r, v_tests)["NDCG@10"].mean()))
        S.fit(vs.warm_train, s, S.MAX_EPOCHS, dev, on_epoch=on_epoch)
        stops[s], best_epochs[s] = stop, stop.best_epoch
        min_free = min(min_free, torch.cuda.mem_get_info()[0])
        log(f"validasi SASRec seed {s}: epoch terbaik {stop.best_epoch} dari {len(stop.history)} "
            f"({time.time() - t0:.0f} detik)")
    for s in SEEDS:
        model, vocab = S.fit(tr, s, best_epochs[s], dev)
        r = S.recommend_all(model, {u: hist[u] for u in users}, warm.excluded, vocab, dev)
        F.check_recs(r, warm)
        recs[("sasrec", s)] = r
        min_free = min(min_free, torch.cuda.mem_get_info()[0])
        del model
        log(f"SASRec akhir seed {s} selesai ({time.time() - t0:.0f} detik)")
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    used = max(peak_reserved, (free0 - min_free) / 2**20)
    ac8 = {"available_mib": free0 / 2**20, "peak_mib": used, "peak_reserved_mib": peak_reserved,
           "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
           "ratio": used / (free0 / 2**20), "limit": AC8_LIMIT}
    ac8["pass"] = ac8["ratio"] <= AC8_LIMIT

    # ---- 3. perbandingan; keluarga Holm 4 interval NDCG@10
    res, family = {}, {}
    for v in VERSIONS:
        tb = {m: table(m, v) for m in ("hybrid", "sasrec", "itemknn", "popularity")}
        idx = M.bootstrap_indices(len(tb["hybrid"]))
        cell = {"n_users": int(len(tb["hybrid"])),
                "metrics": {m: {k: M.bootstrap_ci(t[k].to_numpy(), idx) for k in INFO_METRICS} for m, t in tb.items()},
                "diff": {}}
        for a, b in (("hybrid", "sasrec"), ("hybrid", "itemknn"), ("sasrec", "itemknn"), ("hybrid", "popularity")):
            cell["diff"][f"{a}-{b}"] = {}
            for k in INFO_METRICS:
                x, y = tb[a][k], tb[b][k]
                assert x.index.equals(y.index)
                d = {**M.paired_bootstrap_diff(x.to_numpy(), y.to_numpy(), idx),
                     "p_boot": F.bootstrap_p(x.to_numpy() - y.to_numpy(), idx)}
                cell["diff"][f"{a}-{b}"][k] = d
                if a == "hybrid" and b in ("sasrec", "itemknn") and k == "NDCG@10":
                    family[f"{v}/hybrid-{b}"] = d
        res[v] = cell
    adj = F.holm_adjust({k: d["p_boot"] for k, d in family.items()})
    for k, d in family.items():
        d["p_holm"] = adj[k]
        d["verdict"] = verdict(d)

    out = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/ac3.md (20 Des 2026)", "exploratory": True, "run_once": True,
        "sasrec": {"d": S.D, "blocks": S.BLOCKS, "heads": S.HEADS, "dropout": S.DROPOUT, "maxlen": S.MAXLEN,
                   "lr": S.LR, "betas": list(S.BETAS), "batch": S.BATCH, "max_epochs": S.MAX_EPOCHS,
                   "patience": S.PATIENCE, "best_epochs": best_epochs,
                   "validation_curves": {s: stops[s].history for s in SEEDS},
                   "validation_best_ndcg10": {s: stops[s].best for s in SEEDS},
                   "T_val_epoch": int(vs.T), "n_validation_users": len(v_tests)},
        "AC3_family": {k: {**d} for k, d in family.items()},
        "results": res,
        "per_seed_ndcg10_all": {m: [float(F.metric_table(recs[(m, s)], tests["all"])["NDCG@10"].mean()) for s in SEEDS]
                                for m in ("hybrid", "sasrec")},
        "AC8": ac8, "versions": {"torch": torch.__version__},
        "runtime_seconds": round(time.time() - t0),
    }
    OUT.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")

    print("\n=== AC3 (eksploratif): pengguna hangat, NDCG@10, Holm atas 4 interval ===")
    for k, d in family.items():
        print(f"{k:22s} {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] p_Holm {d['p_holm']:.3f} -> {d['verdict']}")
    for v, cell in res.items():
        print(f"\n{v} (n={cell['n_users']}): " + ", ".join(
            f"{m} {x['NDCG@10']['mean']:.4f}" for m, x in cell["metrics"].items()))
        for key, dd in cell["diff"].items():
            print(f"   Δ{key:18s} " + ", ".join(f"{k} {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"
                                                for k, d in dd.items() if k != "MAP@10"))
    print(f"\nSASRec epoch terbaik per seed: {best_epochs}")
    print(f"AC8: puncak {used:.0f} MiB dari {ac8['available_mib']:.0f} MiB = {ac8['ratio']:.1%} "
          f"({'lulus' if ac8['pass'] else 'GAGAL'})")
    log(f"selesai; hasil di {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
