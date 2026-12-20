"""AC4: implementasi ulang Lu dan Kan 2023, protokol replikasi (docs/ac4.md, 20 Des 2026).

Dijalankan SEKALI. Pengaman sebelum data dibaca: hasil atau penanda sudah ada -> berhenti;
``verify_frozen`` (kode ter-commit, working tree bersih, file beku utuh); hash input mentah.
Urutan: validasi (film kedua dari akhir) untuk memilih epoch per mode -> latih ulang tanpa film uji
-> evaluasi uji (1 positif + 99 negatif seed 42) -> aturan arah temuan yang ditetapkan sebelum run.

Pemakaian: ~/venvs/personarec/bin/python scripts/run_ac4.py
Keluaran (agregat, tanpa userid): data/processed/results_ac4_v6.json, penanda data/processed/ac4_v6.started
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

from personarec import hybrid as H  # noqa: E402
from personarec import metrics as M  # noqa: E402
from personarec import ncf as N  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
MANIFEST = ROOT / "configs" / "hybrid_frozen.json"
OUT = PROC / "results_ac4_v6.json"
STARTED = PROC / "ac4_v6.started"
SEEDS = (42, 43, 44, 45, 46)
MODES = ("personality", "placebo", "none")
AC8_LIMIT = 0.80
PAPER_P2018 = {"note": "Tabel 5 Lu dan Kan 2023, 678 pengguna; TIDAK dibandingkan (D19)",
               "NCF+Soft-labeled": {"HR@10": 0.805, "NDCG@10": 0.511},
               "NCF+Same": {"HR@10": 0.777, "NDCG@10": 0.502},
               "NCF+Random": {"HR@10": 0.777, "NDCG@10": 0.504}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def direction(diff: dict) -> dict:
    """Aturan butir 7: 'arah sama' jika mean > 0; 'didukung' hanya jika ci_low > 0."""
    same = bool(diff["mean"] > 0)
    supported = bool(diff["ci_low"] > 0)
    return {"same_direction": same, "supported": supported,
            "verdict": "didukung" if supported else ("arah sama, tidak didukung" if same else "arah berbeda")}


def main() -> int:
    t0 = time.time()
    if OUT.exists() or STARTED.exists():
        log(f"{OUT.name} atau {STARTED.name} sudah ada: AC4 tidak boleh dijalankan ulang. Berhenti.")
        return 1
    H.verify_frozen(MANIFEST, ROOT)
    log("guard lolos: kode ter-commit, working tree bersih, file beku utuh")
    from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file
    for name in ("personality-data.csv", "ratings.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            log(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    import torch
    if not torch.cuda.is_available():
        log("CUDA tidak tersedia. Berhenti.")
        return 1
    STARTED.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")

    from personarec.quiz import personality_map, placebo_map
    from personarec.split import read_frozen_segments

    ratings = load_ratings_dedup(RAW / "ratings.csv")
    users = sorted(read_frozen_segments(PROC / "split_v6_frozen.csv")["userid"])       # 1.819 eligible
    data = N.leave_last_out(ratings, users)
    del ratings
    n_users, n_items = len(data.users), len(data.items)
    test_neg = N.eval_negatives(data.rated, n_items, N.TEST_NEG_SEED)
    val_neg = N.eval_negatives(data.rated, n_items, N.VAL_NEG_SEED)
    pers, _ = load_personality(RAW / "personality-data.csv")
    pmap = personality_map(pers, data.users)
    traits = {"personality": {s: N.trait_matrix(data.users, pmap) for s in SEEDS},
              "placebo": {s: N.trait_matrix(data.users, placebo_map(pmap, s)) for s in SEEDS},
              "none": {s: None for s in SEEDS}}
    log(f"pengguna {n_users}, film {n_items}, latih penuh {len(data.train_full)}, latih validasi {len(data.train_val)}")

    dev = "cuda"
    torch.cuda.empty_cache()
    free0, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    vram_end_min_free = free0

    # ---- 1. validasi: kurva NDCG@10 per epoch, per mode dan seed; epoch dipilih per mode
    curves = {m: {} for m in MODES}
    for mode in MODES:
        for s in SEEDS:
            c = []
            N.train(data.train_val, n_users, n_items, traits[mode][s], s, N.MAX_EPOCHS, dev,
                    on_epoch=lambda ep, mdl, c=c: c.append(float(N.evaluate(mdl, data.val_item, val_neg, dev)["NDCG@10"].mean())))
            curves[mode][s] = c
            vram_end_min_free = min(vram_end_min_free, torch.cuda.mem_get_info()[0])
            log(f"validasi {mode} seed {s} selesai ({time.time() - t0:.0f} detik)")
    epochs = {m: N.select_epoch([curves[m][s] for s in SEEDS]) for m in MODES}
    log(f"epoch terpilih: {epochs}")

    # ---- 2. model akhir (tanpa film uji) dan evaluasi uji
    per_user = {m: [] for m in MODES}
    for mode in MODES:
        for s in SEEDS:
            mdl = N.train(data.train_full, n_users, n_items, traits[mode][s], s, epochs[mode], dev)
            per_user[mode].append(N.evaluate(mdl, data.test_item, test_neg, dev))
            vram_end_min_free = min(vram_end_min_free, torch.cuda.mem_get_info()[0])
            del mdl
            log(f"akhir {mode} seed {s} selesai ({time.time() - t0:.0f} detik)")
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    device_used = (free0 - vram_end_min_free) / 2**20
    used = max(peak_reserved, device_used)
    ac8 = {"available_mib": free0 / 2**20, "total_mib": total / 2**20, "peak_mib": used,
           "peak_reserved_mib": peak_reserved, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
           "device_used_by_stage_mib": device_used, "ratio": used / (free0 / 2**20), "limit": AC8_LIMIT}
    ac8["pass"] = ac8["ratio"] <= AC8_LIMIT

    avg = {m: sum(per_user[m]) / len(SEEDS) for m in MODES}
    idx = M.bootstrap_indices(n_users)
    metrics = {m: {k: M.bootstrap_ci(avg[m][k].to_numpy(), idx) for k in avg[m].columns} for m in MODES}
    diffs = {f"personality-{c}": {k: M.paired_bootstrap_diff(avg["personality"][k].to_numpy(), avg[c][k].to_numpy(), idx)
                                  for k in avg["personality"].columns} for c in ("placebo", "none")}
    primary = diffs["personality-placebo"]["NDCG@10"]
    verdict = direction(primary)
    per_seed = {m: [float(t["NDCG@10"].mean()) for t in per_user[m]] for m in MODES}

    out = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/ac4.md (20 Des 2026)", "protocol": "replikasi (D19), bukan protokol PersonaRec",
        "run_once": True, "n_users": n_users, "n_items": n_items,
        "n_train_full": int(len(data.train_full)), "n_train_val": int(len(data.train_val)),
        "hyperparameters": {"emb": N.EMB_DIM, "trait_dim": N.TRAIT_DIM, "layers": list(N.LAYERS), "lr": N.LR,
                            "batch": N.BATCH, "train_neg": N.N_TRAIN_NEG, "max_epochs": N.MAX_EPOCHS,
                            "eval_neg": N.N_EVAL_NEG, "test_neg_seed": N.TEST_NEG_SEED, "val_neg_seed": N.VAL_NEG_SEED},
        "seeds": list(SEEDS), "bootstrap": {"n": M.N_BOOTSTRAP, "seed": M.BOOTSTRAP_SEED},
        "validation_curves_mean": {m: np.mean([curves[m][s] for s in SEEDS], axis=0).tolist() for m in MODES},
        "selected_epochs": epochs,
        "AC4": {**primary, **verdict, "rule": "arah sama: mean > 0; didukung: ci_low > 0 (NDCG@10, kepribadian - placebo)"},
        "metrics": metrics, "diff": diffs, "per_seed_ndcg10": per_seed,
        "AC8": ac8, "paper_reference_not_compared": PAPER_P2018,
        "versions": {"torch": torch.__version__, "cuda": torch.version.cuda},
        "runtime_seconds": round(time.time() - t0),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== AC4: kepribadian - placebo permutasi, NDCG@10 (1 positif + 99 negatif, n = %d) ===" % n_users)
    print(f"{primary['mean']:+.4f} [{primary['ci_low']:+.4f}, {primary['ci_high']:+.4f}] -> {verdict['verdict']}")
    print(f"epoch terpilih: {epochs}")
    for m in MODES:
        print(f"{m:12s} " + ", ".join(f"{k} {v['mean']:.4f}" for k, v in metrics[m].items()))
    for key, dd in diffs.items():
        for k, d in dd.items():
            print(f"   Δ{key:22s} {k:8s} {d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
    print(f"NDCG@10 per seed: {per_seed}")
    print(f"AC8: puncak {used:.0f} MiB dari {ac8['available_mib']:.0f} MiB = {ac8['ratio']:.1%} "
          f"({'lulus' if ac8['pass'] else 'GAGAL'})")
    log(f"selesai; hasil di {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
