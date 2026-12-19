"""Hybrid: pilih hiperparameter ranker di V, latih model akhir, lalu bekukan (docs/hybrid.md).

Data uji TIDAK disentuh. Semua data dari ``training_ratings(split)`` (rating hangat t < T).
Pemakaian: ~/venvs/personarec/bin/python scripts/run_hybrid_validation.py
Keluaran:
- data/processed/hybrid_v6/*.txt (model LightGBM; turunan Personality 2018, tidak masuk git)
- data/processed/results_hybrid_validation_v6.json (agregat)
- configs/hybrid_frozen.json (konfigurasi, hash, angka agregat; untuk di-commit oleh Faisa)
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

from personarec import hybrid as H  # noqa: E402
from personarec import metrics as M  # noqa: E402
from personarec.data import PRD_INPUT_SHA256, PRD_SPLIT_SHA256, load_personality, load_ratings_dedup, sha256_file  # noqa: E402
from personarec.evaluation import training_ratings, validation_split  # noqa: E402
from personarec.quiz import personality_map, placebo_map  # noqa: E402
from personarec.split import RELEVANT_THRESHOLD, load_frozen_split  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
MODEL_DIR = PROC / "hybrid_v6"
MANIFEST = ROOT / "configs" / "hybrid_frozen.json"
LOG = []


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.append(line)


class FrameStore:
    """Frame grup disimpan ke disk per (tahap, segmen, mode, seed); memuat userid, jadi berada di
    data/processed (tidak masuk git) dan dihapus di akhir."""

    def __init__(self, d: Path):
        self.dir = d
        d.mkdir(parents=True, exist_ok=True)
        self.buf, self.aliases = {}, {}

    def _path(self, key):
        return self.dir / ("_".join(map(str, key)) + ".pkl")

    def add(self, key, df):
        self.buf.setdefault(key, []).append(df)

    def alias(self, key, src):
        self.aliases[key] = src

    def flush(self):
        for key, lst in self.buf.items():
            pd.to_pickle(pd.concat(lst, ignore_index=True), self._path(key))
        self.buf = {}

    def load(self, key):
        return pd.read_pickle(self._path(self.aliases.get(key, key)))

    def cleanup(self):
        for p in self.dir.glob("*.pkl"):
            p.unlink()
        self.dir.rmdir()


def ndcg_users(recs: dict, queries: list) -> pd.Series:
    """NDCG@10 per pengguna eligible (minimal satu target relevan), urut userid."""
    out = {q.userid: M.ndcg_at_k(recs[q.userid], q.targets, 10) for q in queries
           if any(r >= RELEVANT_THRESHOLD for r in q.targets.values())}
    return pd.Series(out).sort_index()


def main() -> int:
    t0 = time.time()
    for name in ("personality-data.csv", "ratings.csv", "movies.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            log(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    tr = training_ratings(split)
    if (tr["t"] >= split.T).any() or set(tr["userid"]) & set(split.cold_users):
        log("data latih memuat rating >= T atau pengguna cold start. Berhenti.")
        return 1
    t_val = validation_split(split)[0].T
    R, V = H.partition_users(tr)
    catalog = set(ratings["movieId"])
    del ratings
    pers, _ = load_personality(RAW / "personality-data.csv")
    pmap = personality_map(pers, list(split.cold_users) + list(split.warm_users))
    emb = np.load(PROC / "movie_emb_d13.npy")
    emb_ids = np.load(PROC / "movie_emb_d13_ids.npy")
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "title", "genres"])
    log(f"R {len(R)}, V {len(V)}, T_val {t_val}, rating latih {len(tr)}")

    store = FrameStore(MODEL_DIR / "frames")
    vqueries = {}
    shared = {}                                     # generator untuk data fit yang sama di semua seed

    def run_plan(stage, seed, name, pool, qs, cache_key):
        pl = placebo_map(pmap, seed)
        if cache_key in shared:
            gens, caches = shared[cache_key]
            gens.set_placebo(pool, catalog, pl)
        else:
            gens = H.Generators(emb, emb_ids, movies).fit(pool, catalog, {"personality": pmap, "placebo": pl})
            caches = {}
            if cache_key is not None:
                shared[cache_key] = (gens, caches)
        for seg, ql in qs.items():
            reuse = cache_key is not None and seed != H.SEEDS[0]     # asli dan none tidak bergantung seed
            modes = ("placebo",) if reuse else H.MODES
            out = H.build_groups(gens, ql, seg, modes, cache=caches.setdefault(seg, {}))
            for m, f in out.items():
                store.add((stage, seg, m, seed), f)
            if reuse:
                for m in ("personality", "none"):
                    store.alias((stage, seg, m, seed), (stage, seg, m, H.SEEDS[0]))
            if stage == "valid":
                vqueries[seg] = ql
        return gens

    # ---- 1. grup validasi (V) dan grup latih (R), per seed; disimpan ke disk (float32)
    pop_valid = {}
    for seed in H.SEEDS:
        for name, pool, qs in H.plan_fits(tr, R, V, seed, t_val, "valid"):
            gens = run_plan("valid", seed, name, pool, qs, ("valid", name))
            for seg, ql in qs.items():
                pop_valid[seg] = {q.userid: gens.pop.recommend(q.excluded, 10) for q in ql}
        for name, pool, qs in H.plan_fits(tr, R, V, seed, t_val, "train"):
            key = ("train", name) if name == "warm" else None
            run_plan("train", seed, name, pool, qs, key)
        store.flush()
        log(f"grup seed {seed} selesai ({time.time() - t0:.0f} detik)")
    shared.pop(("train", "warm"), None)

    # ---- 2. pemilihan hiperparameter per segmen DAN per mode (perubahan butir 7, 19 Des 2026):
    #      grid, prosedur, kriteria, dan early stopping sama; placebo seed s memakai permutasi s.
    NAME = {"personality": "hybrid", "placebo": "placebo", "none": "none"}
    sel, rec_cache = {}, {}
    for seg in H.SEGMENTS:
        sel[seg] = {}
        for mode in H.MODES:
            cols = H.features(seg, mode)
            scores, iters = [], {}
            for ci, cfg in enumerate(H.GRID):
                per_seed = []
                for seed in H.SEEDS:
                    trf, vaf = store.load(("train", seg, mode, seed)), store.load(("valid", seg, mode, seed))
                    b = H.train_ranker(trf, cols, H.params(cfg["num_leaves"], cfg["min_data_in_leaf"], seed),
                                       H.MAX_ROUNDS, valid=vaf)
                    nd = ndcg_users(H.rank(vaf, b, cols), vqueries[seg])
                    per_seed.append(float(nd.mean()))
                    iters[(ci, seed)] = int(b.best_iteration)
                    rec_cache[(seg, mode, ci, seed)] = nd
                scores.append({"cfg": cfg, "ndcg10_mean_over_seeds": float(np.mean(per_seed)), "per_seed": per_seed,
                               "best_iter": [iters[(ci, s_)] for s_ in H.SEEDS]})
            bi = max(range(len(H.GRID)), key=lambda i: (scores[i]["ndcg10_mean_over_seeds"], -i))  # seri: lebih sederhana
            sel[seg][mode] = {"grid": scores, "selected": H.GRID[bi], "selected_index": bi,
                              "rounds": {s_: iters[(bi, s_)] for s_ in H.SEEDS}}
            log(f"{seg}/{NAME[mode]}: terpilih {H.GRID[bi]} NDCG@10 V {scores[bi]['ndcg10_mean_over_seeds']:.4f} "
                f"round {list(sel[seg][mode]['rounds'].values())}")

    # ---- 3. perbandingan di V: hybrid vs placebo vs tanpa kepribadian vs popularity (eksploratif)
    valid_report = {}
    for seg in H.SEGMENTS:
        per = {NAME[m]: [rec_cache[(seg, m, sel[seg][m]["selected_index"], s_)] for s_ in H.SEEDS] for m in H.MODES}
        pop = ndcg_users(pop_valid[seg], vqueries[seg])
        avg = {k: pd.concat(v, axis=1).mean(axis=1) for k, v in per.items()}
        avg["popularity"] = pop
        users = avg["hybrid"].index
        assert all(a.index.equals(users) for a in avg.values())
        idx = M.bootstrap_indices(len(users))
        valid_report[seg] = {
            "n_users": int(len(users)),
            "ndcg10": {k: M.bootstrap_ci(a.to_numpy(), idx) for k, a in avg.items()},
            "ndcg10_per_seed": {k: [float(x.mean()) for x in v] for k, v in per.items()},
            "diff_exploratory": {f"hybrid-{k}": M.paired_bootstrap_diff(avg["hybrid"].to_numpy(), avg[k].to_numpy(), idx)
                                 for k in ("placebo", "none", "popularity")},
        }
        # recall kandidat per sumber (AC6, validasi; kepribadian asli, seed 42)
        f = store.load(("valid", seg, "personality", H.SEEDS[0]))
        rel = {q.userid: {m for m, r in q.targets.items() if r >= RELEVANT_THRESHOLD} for q in vqueries[seg]}
        rel = {u: s for u, s in rel.items() if s}
        rec_src = {}
        for s in H.segment_sources(seg, "personality") + ("union",):
            hit = tot = 0
            for u, g in f[f["userid"].isin(set(rel))].groupby("userid"):
                inc = set(g["movieId"]) if s == "union" else set(g.loc[g[f"in_{s}"] > 0, "movieId"])
                hit += len(rel[u] & inc)
                tot += len(rel[u])
            rec_src[s] = hit / tot if tot else float("nan")
        valid_report[seg]["candidate_recall_relevant"] = rec_src
        r = valid_report[seg]
        log(f"V {seg} (n={r['n_users']}): " + ", ".join(f"{k} {v['mean']:.4f}" for k, v in r["ndcg10"].items()))
        for k, d in r["diff_exploratory"].items():
            log(f"   Δ{k}: {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
        log(f"   recall kandidat: { {k: round(v, 3) for k, v in rec_src.items()} }")

    # ---- 4. model akhir pada grup R ∪ V, per seed (frame dibuang setelah dipakai), lalu bekukan
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for seed in H.SEEDS:
        for name, pool, qs in H.plan_fits(tr, R, V, seed, t_val, "final"):
            key = ("valid", "warm_valid") if name == "warm" else None       # data fit sama: t < T_val, semua
            run_plan("final", seed, name, pool, qs, key)
        store.flush()
        for seg in H.SEGMENTS:
            for mode in H.MODES:
                cfg = sel[seg][mode]["selected"]
                cols = H.features(seg, mode)
                b = H.train_ranker(store.load(("final", seg, mode, seed)), cols,
                                   H.params(cfg["num_leaves"], cfg["min_data_in_leaf"], seed),
                                   sel[seg][mode]["rounds"][seed])
                p = MODEL_DIR / f"ranker_{seg}_{mode}_{seed}.txt"
                b.save_model(str(p))
                artifacts[str(p.relative_to(ROOT))] = H.sha256_path(p)
        log(f"model akhir seed {seed} selesai ({time.time() - t0:.0f} detik)")
    store.cleanup()
    code = sorted((ROOT / "src" / "personarec").glob("*.py")) + [Path(__file__), ROOT / "pyproject.toml",
                                                                  ROOT / "requirements" / "constraints-ranker.txt"]
    data = [PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", PROC / "movie_emb_d13.npy",
            PROC / "movie_emb_d13_ids.npy"]
    for p in code + data:
        artifacts[str(p.relative_to(ROOT))] = H.sha256_path(p)
    if artifacts["data/processed/split_v6_frozen.csv"] != PRD_SPLIT_SHA256:
        log("hash split tidak cocok dengan PRD. Berhenti.")
        return 1

    summary = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/hybrid.md (19 Des 2026)",
        "test_data_used": False,
        "users": {"R": len(R), "V": len(V)}, "T_val_epoch": int(t_val),
        "generators": {"n_per_source": H.N_PER_SOURCE, "itemknn_k": H.KNN_K, "content_n": H.CONTENT_N,
                       "quiz_k": H.QUIZ_K, "segment_sources": H.SEGMENT_SOURCES},
        "seeds": list(H.SEEDS), "n_folds": H.N_FOLDS,
        "ranker": {"learning_rate": H.LEARNING_RATE, "max_rounds": H.MAX_ROUNDS, "early_stop": H.EARLY_STOP,
                   "tuning": "per segmen dan per mode (perubahan butir 7, 19 Des 2026)",
                   "selected": {seg: {NAME[m]: {"cfg": sel[seg][m]["selected"], "rounds": sel[seg][m]["rounds"]}
                                      for m in H.MODES} for seg in H.SEGMENTS}},
        "validation": valid_report,
        "selection_grid": {seg: {NAME[m]: sel[seg][m]["grid"] for m in H.MODES} for seg in H.SEGMENTS},
        "versions": {"lightgbm": __import__("lightgbm").__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (PROC / "results_hybrid_validation_v6.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    MANIFEST.parent.mkdir(exist_ok=True)
    manifest = {**summary, "artifact_sha256": artifacts,
                "note": "Dibekukan sebelum uji. Uji hanya setelah Faisa commit file ini dan memberi izin terpisah."}
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    log(f"Dibekukan: {MANIFEST.relative_to(ROOT)} ({len(artifacts)} hash). Waktu {time.time() - t0:.0f} detik")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
