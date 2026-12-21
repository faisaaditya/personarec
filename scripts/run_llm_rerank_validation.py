"""Reranker LLM (skor pointwise ya/tidak) di pengguna validasi V, cold start K = 5 (docs/llm_rerank_feasibility.md).

Data uji TIDAK disentuh. Top-20 hybrid untuk V direproduksi dengan jalur validasi hybrid
(ranker dilatih di grup R dengan konfigurasi terpilih dan early stopping di V, per seed); NDCG@10
hybrid per seed dan jumlah round harus sama persis dengan configs/hybrid_frozen.json.

Pemakaian (Linux/WSL2; RAM Windows harus longgar, lihat docs):
  HF_HUB_OFFLINE=1 ~/venvs/personarec/bin/python scripts/run_llm_rerank_validation.py --smoke
      30 pengguna V, seed 42: kecepatan, VRAM, sebaran skor. TANPA NDCG.
  HF_HUB_OFFLINE=1 ~/venvs/personarec/bin/python scripts/run_llm_rerank_validation.py
      validasi penuh (241 pengguna, seed 42-46), lalu tulis configs/llm_rerank_frozen.json.
Keluaran agregat tanpa userid di data/processed/ (tidak masuk git).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import hybrid as H  # noqa: E402
from personarec import llm_rerank as L  # noqa: E402
from personarec import metrics as M  # noqa: E402
from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file  # noqa: E402
from personarec.evaluation import training_ratings, validation_split  # noqa: E402
from personarec.quiz import personality_map, placebo_map  # noqa: E402
from personarec.split import RELEVANT_THRESHOLD, load_frozen_split  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
HYBRID_MANIFEST = ROOT / "configs" / "hybrid_frozen.json"
LLM_MANIFEST = ROOT / "configs" / "llm_rerank_frozen.json"
SEG = "k5"
N_SMOKE = 30


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def eligible(queries) -> list:
    return [q for q in queries if any(r >= RELEVANT_THRESHOLD for r in q.targets.values())]


def hybrid_valid_top20(tr, R, V, t_val, seed, catalog, pmap, emb, emb_ids, movies, man, valid_gens):
    """Top-20 hybrid (mode kepribadian) untuk kueri V K = 5, satu seed, dengan cek reproduksi."""
    sel = man["ranker"]["selected"][SEG]["hybrid"]
    cols = H.features(SEG, "personality")
    train = []
    for name, pool, qs in H.plan_fits(tr, R, V, seed, t_val, "train"):
        if name == "warm":
            continue
        g = H.Generators(emb, emb_ids, movies).fit(pool, catalog, {"personality": pmap})
        train.append(H.build_groups(g, qs[SEG], SEG, ("personality",))["personality"])
    (name, pool, qs), = [p for p in H.plan_fits(tr, R, V, seed, t_val, "valid") if p[0] == "cold_valid"]
    if "gens" not in valid_gens:
        valid_gens["gens"] = H.Generators(emb, emb_ids, movies).fit(pool, catalog, {"personality": pmap})
        valid_gens["frame"] = H.build_groups(valid_gens["gens"], qs[SEG], SEG, ("personality",))["personality"]
    vaf = valid_gens["frame"]
    b = H.train_ranker(pd.concat(train, ignore_index=True), cols,
                       H.params(sel["cfg"]["num_leaves"], sel["cfg"]["min_data_in_leaf"], seed),
                       H.MAX_ROUNDS, valid=vaf)
    if int(b.best_iteration) != int(sel["rounds"][str(seed)]):
        raise AssertionError(f"round seed {seed} tidak sama dengan file beku")
    top20 = H.rank(vaf, b, cols, k=L.K_IN)
    el = eligible(qs[SEG])
    nd = np.mean([M.ndcg_at_k(top20[q.userid][:10], q.targets, 10) for q in el])
    want = man["validation"][SEG]["ndcg10_per_seed"]["hybrid"][H.SEEDS.index(seed)]
    if abs(nd - want) > 1e-12:
        raise AssertionError(f"NDCG@10 hybrid V seed {seed} {nd} != beku {want}")
    return top20, el


def build_prompts(qs, top20, traits_map, context_map, info):
    """20 prompt per pengguna (urutan peringkat hybrid), diratakan; baris skor = pengguna."""
    prompts, cands = [], []
    for q in qs:
        c = top20[q.userid]
        L.check_prompt_inputs([m for m, _ in context_map[q.userid]], c, q.targets, q.excluded)
        prompts += L.make_prompts(traits_map[q.userid], context_map[q.userid], c, info)
        cands.append(c)
    return prompts, cands


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    out = PROC / ("llm_rerank_smoke_v6.json" if args.smoke else "results_llm_rerank_validation_v6.json")

    # ---- 0. pengaman
    L.cuda_preflight()
    log(f"preflight CUDA >= {L.PREFLIGHT_GIB} GiB lolos")
    man = H.verify_frozen(HYBRID_MANIFEST, ROOT, check_git=False)
    for name in ("personality-data.csv", "ratings.csv", "movies.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            log(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    if L.template_sha256() != L.TEMPLATE_SHA256:
        log("hash template prompt berubah. Berhenti.")
        return 1
    model_info = L.verify_model()
    log(f"guard lolos: {len(man['artifact_sha256'])} hash hybrid, input, template, bobot model")

    # ---- 1. data latih saja (sama dengan run_hybrid_validation.py)
    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    tr = training_ratings(split)
    t_val = validation_split(split)[0].T
    R, V = H.partition_users(tr)
    catalog = set(ratings["movieId"])
    del ratings
    pers, _ = load_personality(RAW / "personality-data.csv")
    pmap = personality_map(pers, list(split.cold_users) + list(split.warm_users))
    emb = np.load(PROC / "movie_emb_d13.npy")
    emb_ids = np.load(PROC / "movie_emb_d13_ids.npy")
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "title", "genres"])
    info = L.film_info(movies)
    context_map = {u: list(zip(g["movieId"].head(5).astype(int), g["rating"].head(5)))
                   for u, g in tr[tr["userid"].isin(set(V))].groupby("userid", sort=True)}

    seeds = H.SEEDS[:1] if args.smoke else H.SEEDS
    valid_gens, top20s, users = {}, {}, None
    for seed in seeds:
        top20s[seed], el = hybrid_valid_top20(tr, R, V, t_val, seed, catalog, pmap, emb, emb_ids, movies, man,
                                              valid_gens)
        users = el if users is None else users
        log(f"hybrid V seed {seed} direproduksi persis ({len(el)} pengguna, {time.time() - t0:.0f} detik)")
    if args.smoke:
        pick = sorted(np.random.default_rng(42).choice(len(users), N_SMOKE, replace=False))
        users = [users[i] for i in pick]

    # ---- 2. LLM
    import torch

    L.cuda_preflight()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    scorer = L.LLMScorer()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t1
    vram_load = torch.cuda.memory_allocated() / 2**30
    scorer.score(L.make_prompts(pmap[users[0].userid], context_map[users[0].userid],
                                top20s[seeds[0]][users[0].userid], info)[:12])     # warmup, tidak dihitung
    consistency = scorer.check_consistency(L.make_prompts(pmap[users[0].userid], context_map[users[0].userid],
                                                          top20s[seeds[0]][users[0].userid], info))
    if consistency > 0.5:
        raise AssertionError(f"logit Yes/No float32 menyimpang {consistency} dari logit model")
    log(f"logit Yes/No float32 vs bf16 model: selisih maks {consistency:.4f}")
    scorer.reset_stats()
    torch.cuda.reset_peak_memory_stats()

    runs, timing = {}, {"prompts": 0, "seconds": 0.0}

    def run(seed, mode):
        traits = pmap if mode == "llm" else placebo_map(pmap, seed)
        prompts, cands = build_prompts(users, top20s[seed], traits, context_map, info)
        torch.cuda.synchronize()
        a = time.perf_counter()
        sc = scorer.score(prompts)
        torch.cuda.synchronize()
        timing["seconds"] += time.perf_counter() - a
        timing["prompts"] += len(prompts)
        return sc.reshape(len(users), L.K_IN), cands

    for seed in seeds:
        for mode in L.LLM_MODES:
            runs[(seed, mode)] = run(seed, mode)
        log(f"LLM seed {seed} selesai ({time.time() - t0:.0f} detik)")
    speed = {"load_s": load_s, "vram_after_load_gib": vram_load,
             "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
             "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
             "prompts": timing["prompts"], "prompts_per_s": timing["prompts"] / timing["seconds"],
             "prefill_tok_per_s": scorer.n_prompt_tokens / timing["seconds"],
             "mean_prompt_tokens": scorer.n_prompt_tokens / timing["prompts"],
             "argmax_not_yes_no_pct": 100 * scorer.argmax_not_answer / timing["prompts"],
             "yes_no_mass_median": float(np.median(scorer.answer_mass)),
             "yes_no_mass_min": float(np.min(scorer.answer_mass)),
             "seconds_per_user": timing["seconds"] / (len(seeds) * len(L.LLM_MODES) * len(users)),
             "batch_size": L.BATCH_SIZE, "answer_logits_dtype": L.ANSWER_LOGITS_DTYPE,
             "max_abs_diff_fp32_vs_bf16_answer_logits": consistency}
    unknown = sum(m not in info for s in seeds for q in users for m in top20s[s][q.userid])
    speed["unknown_title_candidates_pct"] = 100 * unknown / (len(seeds) * len(users) * L.K_IN)
    log("kecepatan: " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in speed.items()}))

    common = {"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "decisions": "docs/llm_rerank_feasibility.md (21 Des 2026)", "test_data_used": False,
              "segment": SEG, "seeds": list(seeds), "n_users": len(users), "template_sha256": L.TEMPLATE_SHA256,
              "model": model_info, "speed": speed}

    if args.smoke:
        # ---- 3a. sebaran skor (tanpa NDCG), seed 42
        sc, cands = runs[(seeds[0], "llm")]
        sc_p, _ = runs[(seeds[0], "llm_placebo")]
        p_yes = np.exp(sc)
        rho = [pd.Series(r).corr(pd.Series(-np.arange(L.K_IN, dtype=float)), method="spearman") for r in sc]
        top10_same_as_hybrid = [len(set(L.rerank(c, r)) & set(c[:10])) for c, r in zip(cands, sc)]
        top10_same_as_placebo = [len(set(L.rerank(c, r)) & set(L.rerank(c, rp)))
                                 for c, r, rp in zip(cands, sc, sc_p)]
        dist = {
            "p_yes_quantiles_0_10_50_90_100": np.quantile(p_yes, [0, .1, .5, .9, 1]).round(4).tolist(),
            "share_p_yes_gt_0_5": float((p_yes > 0.5).mean()),
            "mean_within_user_std_log_p_yes": float(sc.std(axis=1).mean()),
            "mean_distinct_scores_per_user": float(np.mean([len(np.unique(r)) for r in sc])),
            "min_distinct_scores_per_user": int(min(len(np.unique(r)) for r in sc)),
            "share_users_all_20_distinct": float(np.mean([len(np.unique(r)) == L.K_IN for r in sc])),
            "mean_spearman_llm_score_vs_hybrid_rank": float(np.nanmean(rho)),
            "mean_overlap_llm_top10_vs_hybrid_top10": float(np.mean(top10_same_as_hybrid)),
            "mean_overlap_llm_top10_vs_llm_placebo_top10": float(np.mean(top10_same_as_placebo)),
            "mean_abs_diff_log_p_yes_llm_vs_placebo": float(np.abs(sc - sc_p).mean()),
            "corr_llm_vs_placebo_scores": float(np.corrcoef(sc.ravel(), sc_p.ravel())[0, 1]),
        }
        log("sebaran skor: " + json.dumps(dist))
        out.write_text(json.dumps({**common, "run": "smoke", "score_distribution": dist}, indent=2) + "\n")
        log(f"selesai: {out.relative_to(ROOT)} ({time.time() - t0:.0f} detik)")
        return 0

    # ---- 3b. validasi penuh: NDCG@10 hybrid vs LLM vs LLM-placebo (rata-rata per pengguna atas seed)
    per = {"hybrid": [], "llm": [], "llm_placebo": []}
    rec20 = []
    for seed in seeds:
        per["hybrid"].append(pd.Series({q.userid: M.ndcg_at_k(top20s[seed][q.userid][:10], q.targets, 10)
                                        for q in users}))
        for mode in L.LLM_MODES:
            sc, cands = runs[(seed, mode)]
            per[mode].append(pd.Series({q.userid: M.ndcg_at_k(L.rerank(c, s), q.targets, 10)
                                        for q, c, s in zip(users, cands, sc)}))
        rel = [{m for m, r in q.targets.items() if r >= RELEVANT_THRESHOLD} for q in users]
        rec20.append(sum(len(r & set(top20s[seed][q.userid])) for q, r in zip(users, rel)) / sum(map(len, rel)))
    avg = {k: pd.concat(v, axis=1).mean(axis=1).sort_index() for k, v in per.items()}
    idx = M.bootstrap_indices(len(avg["hybrid"]))
    report = {
        "ndcg10": {k: M.bootstrap_ci(a.to_numpy(), idx) for k, a in avg.items()},
        "ndcg10_per_seed": {k: [float(x.mean()) for x in v] for k, v in per.items()},
        "diff": {"llm-hybrid": M.paired_bootstrap_diff(avg["llm"].to_numpy(), avg["hybrid"].to_numpy(), idx),
                 "llm-llm_placebo": M.paired_bootstrap_diff(avg["llm"].to_numpy(), avg["llm_placebo"].to_numpy(),
                                                            idx)},
        "candidate_recall_relevant_at20_per_seed": rec20,
    }
    for k, d in report["diff"].items():
        log(f"V Δ{k}: {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
    out.write_text(json.dumps({**common, "run": "validation", "validation": report}, indent=2) + "\n")

    # ---- 4. manifest beku (di-commit Faisa sebelum uji)
    files = [ROOT / "src/personarec/llm_rerank.py", Path(__file__), ROOT / "scripts/run_llm_rerank_test.py",
             ROOT / "tests/test_llm_rerank.py", HYBRID_MANIFEST]
    manifest = {**common, "validation": report,
                "config": {"scoring": L.SCORING, "answers": list(L.ANSWERS), "k_in": L.K_IN, "k_out": L.K_OUT,
                           "batch_size": L.BATCH_SIZE, "dtype": L.DTYPE, "padding_side": "left",
                           "enable_thinking": False, "candidate_order": "hybrid rank (prompt per film)",
                           "score": "log P(Yes) normalized over {Yes, No}",
                           "answer_logits_dtype": L.ANSWER_LOGITS_DTYPE,
                           "tie_break": "hybrid rank", "modes": list(L.LLM_MODES), "seeds": list(H.SEEDS)},
                "artifact_sha256": {str(p.relative_to(ROOT)): H.sha256_path(p) for p in files},
                "note": "Dibekukan sebelum uji. Uji hanya setelah Faisa commit file ini dan memberi izin terpisah."}
    LLM_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Dibekukan: {LLM_MANIFEST.relative_to(ROOT)} ({time.time() - t0:.0f} detik)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
