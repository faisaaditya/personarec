"""Uji tahap LLM: LLM-rerank vs hybrid, cold start K = 5, semua item, NDCG@10 (docs/llm_rerank_feasibility.md).

Dijalankan SEKALI, setelah validasi penuh, pembekuan configs/llm_rerank_frozen.json, commit oleh
Faisa, dan izin terpisah. Uji tetap dijalankan apa pun hasil validasi; hasil dilaporkan apa adanya.
Urutan pengaman sebelum data uji dibaca:
1. hasil atau penanda mulai sudah ada -> berhenti;
2. verify_frozen untuk hybrid_frozen.json dan llm_rerank_frozen.json (ter-commit, tree bersih, hash);
3. hash input mentah, hash template prompt, konfigurasi beku, hash bobot model;
4. preflight alokasi CUDA >= 5 GiB.
Uji utama: LLM - hybrid, k5, semua item, NDCG@10, rata-rata per pengguna atas seed 42-46, bootstrap
berpasangan 10.000 kali (seed 42), interval 95%; lulus jika batas bawah > 0. Eksploratif (Holm):
k5 LLM - LLM-placebo, k0 LLM - hybrid, k0 LLM - LLM-placebo.

Pemakaian: HF_HUB_OFFLINE=1 ~/venvs/personarec/bin/python scripts/run_llm_rerank_test.py
Keluaran agregat tanpa userid: data/processed/results_llm_rerank_test_v6.json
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
from personarec import llm_rerank as L  # noqa: E402
from personarec import metrics as M  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
MODEL_DIR = PROC / "hybrid_v6"
HYBRID_MANIFEST = ROOT / "configs" / "hybrid_frozen.json"
LLM_MANIFEST = ROOT / "configs" / "llm_rerank_frozen.json"
OUT = PROC / "results_llm_rerank_test_v6.json"
STARTED = PROC / "llm_rerank_test_v6.started"
SEGS = ("k5", "k0")
PRIMARY = ("k5", "llm-hybrid")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_config(man: dict) -> None:
    c = man["config"]
    want = {"scoring": L.SCORING, "answers": list(L.ANSWERS), "answer_logits_dtype": L.ANSWER_LOGITS_DTYPE, "k_in": L.K_IN, "k_out": L.K_OUT, "batch_size": L.BATCH_SIZE, "dtype": L.DTYPE,
            "modes": list(L.LLM_MODES), "seeds": list(H.SEEDS)}
    for k, v in want.items():
        if c[k] != v:
            raise RuntimeError(f"konfigurasi beku berbeda: {k}")
    if man["template_sha256"] != L.template_sha256() or L.template_sha256() != L.TEMPLATE_SHA256:
        raise RuntimeError("hash template prompt tidak cocok")
    if man["model"]["weights_sha256"] != L.WEIGHTS_SHA256 or man["model"]["revision"] != L.REVISION:
        raise RuntimeError("model beku berbeda")


def main() -> int:
    t0 = time.time()
    # ---- 0. pengaman (sebelum rating atau data uji dibaca)
    L.check_not_started(OUT, STARTED)
    hman = H.verify_frozen(HYBRID_MANIFEST, ROOT)
    lman = H.verify_frozen(LLM_MANIFEST, ROOT)
    check_config(lman)
    from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file
    for name in ("personality-data.csv", "ratings.csv", "movies.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            log(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    model_info = L.verify_model()
    L.cuda_preflight()
    log(f"guard lolos: hybrid {len(hman['artifact_sha256'])} hash, LLM {len(lman['artifact_sha256'])} hash, "
        "input, template, bobot, CUDA")
    STARTED.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")

    import lightgbm as lgb
    import torch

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
    pmap = personality_map(pers, list(split.cold_users) + list(split.warm_users))
    emb = np.load(PROC / "movie_emb_d13.npy")
    emb_ids = np.load(PROC / "movie_emb_d13_ids.npy")
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "title", "genres"])
    info = L.film_info(movies)
    ctx = {u: list(zip(g["movieId"].astype(int), g["rating"]))
           for u, g in split.cold_context.groupby("userid", sort=False)}
    context = {"k5": ctx, "k0": {}}

    # ---- 1. top-20 hybrid dari ranker beku (sama dengan uji utama); cek reproduksi NDCG@10 per seed
    prev = json.loads((PROC / "results_main_test_v6.json").read_text())["per_seed_ndcg10"]
    gens = H.Generators(emb, emb_ids, movies).fit(tr, catalog, {"personality": pmap})
    top20, queries, tests = {}, {}, {}
    for seg in SEGS:
        es = sets[F.TEST_SEGMENT[seg]]
        queries[seg] = F.test_queries(es, split, seg)
        tests[seg] = user_test_dict(es, "all")
        frame = H.build_groups(gens, queries[seg], seg, ("personality",))["personality"]
        for i, seed in enumerate(H.SEEDS):
            b = lgb.Booster(model_file=str(MODEL_DIR / f"ranker_{seg}_personality_{seed}.txt"))
            top20[(seg, seed)] = H.rank(frame, b, H.features(seg, "personality"), k=L.K_IN)
            r10 = {u: v[:10] for u, v in top20[(seg, seed)].items()}
            F.check_recs(r10, es)
            got = F.metric_table(r10, tests[seg])["NDCG@10"].mean()
            if abs(got - prev[f"{seg}/all"]["hybrid"][i]) > 1e-12:
                log(f"hybrid {seg} seed {seed} tidak mereproduksi uji utama. Berhenti; perlu dijelaskan.")
                return 1
    log(f"hybrid mereproduksi NDCG@10 uji utama (2 segmen x 5 seed, {time.time() - t0:.0f} detik)")

    # ---- 2. LLM: sifat asli dan placebo per seed
    scorer = L.LLMScorer()
    torch.cuda.reset_peak_memory_stats()
    recs = {}
    for seg in SEGS:
        es = sets[F.TEST_SEGMENT[seg]]
        for seed in H.SEEDS:
            for mode in L.LLM_MODES:
                traits = pmap if mode == "llm" else placebo_map(pmap, seed)
                prompts, cands = [], []
                for q in queries[seg]:
                    c = top20[(seg, seed)][q.userid]
                    cx = context[seg].get(q.userid, [])
                    L.check_prompt_inputs([m for m, _ in cx], c, tests[seg].get(q.userid, {}), q.excluded)
                    prompts += L.make_prompts(traits[q.userid], cx, c, info)
                    cands.append(c)
                sc = scorer.score(prompts).reshape(len(cands), L.K_IN)
                recs[(mode, seg, seed)] = {q.userid: L.rerank(c, s) for q, c, s in zip(queries[seg], cands, sc)}
                F.check_recs(recs[(mode, seg, seed)], es)
            recs[("hybrid", seg, seed)] = {u: v[:10] for u, v in top20[(seg, seed)].items()}
        log(f"LLM {seg} selesai ({time.time() - t0:.0f} detik)")
    peak = torch.cuda.max_memory_allocated() / 2**30

    # ---- 3. uji utama dan eksploratif
    def table(model, seg):
        return F.mean_over_seeds([F.metric_table(recs[(model, seg, s)], tests[seg]) for s in H.SEEDS])["NDCG@10"]

    results, family = {}, {}
    for seg in SEGS:
        tb = {m: table(m, seg) for m in ("hybrid",) + L.LLM_MODES}
        idx = M.bootstrap_indices(len(tb["hybrid"]))
        cell = {"n_users": int(len(tb["hybrid"])), "ndcg10": {m: M.bootstrap_ci(t.to_numpy(), idx) for m, t in tb.items()},
                "ndcg10_per_seed": {m: [float(F.metric_table(recs[(m, seg, s)], tests[seg])["NDCG@10"].mean())
                                        for s in H.SEEDS] for m in ("hybrid",) + L.LLM_MODES},
                "diff": {}}
        for a, b_ in (("llm", "hybrid"), ("llm", "llm_placebo")):
            d = tb[a].to_numpy() - tb[b_].to_numpy()
            r = {**M.paired_bootstrap_diff(tb[a].to_numpy(), tb[b_].to_numpy(), idx), "p_boot": F.bootstrap_p(d, idx)}
            cell["diff"][f"{a}-{b_}"] = r
            if (seg, f"{a}-{b_}") != PRIMARY:
                family[f"{seg}/{a}-{b_}"] = r
        rel = {u: {m for m, x in t.items() if x >= 4.0} for u, t in tests[seg].items()}
        cell["candidate_recall_relevant_at20_per_seed"] = [
            sum(len(rel[u] & set(top20[(seg, s)][u])) for u in rel) / sum(map(len, rel.values())) for s in H.SEEDS]
        results[seg] = cell
    holm = F.holm_adjust({k: v["p_boot"] for k, v in family.items()})
    primary = results["k5"]["diff"]["llm-hybrid"]
    summary = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/llm_rerank_feasibility.md (21 Des 2026)", "run_once": True, "test_data_used": True,
        "frozen_manifest_sha256": {"hybrid": H.sha256_path(HYBRID_MANIFEST), "llm": H.sha256_path(LLM_MANIFEST)},
        "model": model_info, "peak_vram_gib": peak,
        "primary": {"name": "k5/all/llm-hybrid/NDCG@10", **primary, "pass": bool(primary["ci_low"] > 0)},
        "results": results, "holm_exploratory": holm, "runtime_seconds": time.time() - t0,
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    log(f"uji utama LLM - hybrid k5: {primary['mean']:+.4f} [{primary['ci_low']:+.4f}, {primary['ci_high']:+.4f}] "
        f"-> {'LULUS' if summary['primary']['pass'] else 'TIDAK LULUS'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
