"""AC1: uji hipotesis kepribadian vs selera film (docs/ac1.md, keputusan 19 Des 2026).

Hanya data latih (rating hangat t < T). Pemakaian: ~/venvs/personarec/bin/python scripts/run_ac1.py
Keluaran: data/processed/results_ac1_v6.json (agregat, tanpa userid; tidak masuk git).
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

from personarec import ac1 as A  # noqa: E402
from personarec import metrics as M  # noqa: E402
from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file  # noqa: E402
from personarec.split import load_frozen_split  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
ALPHA = 0.05


def main() -> int:
    t0 = time.time()
    for name in ("personality-data.csv", "movies.csv", "ratings.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            print(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    pers, _ = load_personality(RAW / "personality-data.csv")
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "genres"])
    d = A.analysis_data(split, movies, pers)
    X, n = d["X"], len(d["users"])
    if set(d["users"]) & set(split.cold_users):
        print("ada pengguna cold start di analisis. Berhenti.")
        return 1
    print(f"Pengguna analisis: {n}; rating latih {d['n_train_rows']}, terpakai {d['n_rows_used']}")

    perms = A.permutations(n)
    measures = {"implicit_share": d["share"], "rating_deviation": d["dev"]}
    omni = {k: A.omnibus(X, Y, perms) for k, Y in measures.items()}
    p_holm = A.holm([omni[k]["p"] for k in measures])
    for k, ph in zip(measures, p_holm):
        omni[k]["p_holm"] = float(ph)
    positive = bool((p_holm < ALPHA).any())

    boot = M.bootstrap_indices(n)
    cells = []
    for k, Y in measures.items():
        sc = A.spearman_cells(X, Y, perms, boot)
        sc.insert(0, "measure", k)
        cells.append(sc)
    cells = pd.concat(cells, ignore_index=True)
    cells["genre"] = [A.GENRES[c] for c in cells["col"]]
    cells["trait_name"] = [A.TRAITS[t] for t in cells["trait"]]
    cells["p_holm"] = A.holm(cells["p_perm"].to_numpy())

    out = {
        "analysis": "AC1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/ac1.md (19 Des 2026)",
        "data": {"users": n, "train_rows": d["n_train_rows"], "rows_used": d["n_rows_used"],
                 "films_per_user_median": float(np.median(d["n_films"])),
                 "genres": list(A.GENRES), "min_films_deviation_cell": A.MIN_FILMS_DEV},
        "permutation": {"n": A.N_PERM, "seed": A.PERM_SEED},
        "bootstrap": {"n": M.N_BOOTSTRAP, "seed": M.BOOTSTRAP_SEED},
        "omnibus": omni,
        "verdict": "positif" if positive else "negatif",
        "rule": "positif jika setidaknya satu uji omnibus p < 0,05 setelah Holm atas dua uji",
        "spearman_cells": cells.drop(columns=["col", "trait"]).to_dict(orient="records"),
    }
    (PROC / "results_ac1_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    for k, o in omni.items():
        print(f"\n{k}: rata-rata R² {o['stat_mean_r2']:.4f}; null {o['null_mean']:.4f} "
              f"(q97,5% {o['null_q975']:.4f}); efek {o['effect_excess_r2']:+.4f}; "
              f"efek terdeteksi minimum {o['min_detectable_excess_r2']:.4f}; p {o['p']:.4f}; p Holm {o['p_holm']:.4f}")
        print("  n per genre:", dict(zip(A.GENRES, o["n_per_column"])))
        print("  R² per genre:", {g: round(r, 4) for g, r in zip(A.GENRES, o["r2_per_column"])})
    print(f"\nHasil AC1: {out['verdict'].upper()}")
    sig = cells[cells["p_holm"] < ALPHA]
    print(f"Sel Spearman dengan p Holm < 0,05: {len(sig)} dari {len(cells)}")
    top = cells.reindex(cells["rho"].abs().sort_values(ascending=False).index).head(12)
    print(top[["measure", "trait_name", "genre", "n", "rho", "ci_low", "ci_high", "p_perm", "p_holm"]]
          .round(4).to_string(index=False))
    print(f"\nWaktu: {time.time() - t0:.0f} detik")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
