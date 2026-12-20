"""Bangun demo statis: 243 profil kuis x 10 film hybrid + 10 film popularity (docs/demo.md, 20 Des 2026).

Tidak memakai data uji dan tidak melatih apa pun. Yang dibaca: rating latih (t < T, pengguna hangat),
skor kepribadian pengguna latih, movies.csv, embedding D13, dan ranker beku K = 0 seed 42.
Pengaman sebelum data dibaca: ``verify_frozen(configs/hybrid_frozen.json)`` (ter-commit, working tree
bersih, 62 hash) dan hash input mentah. Tingkat kuis harus sama persis dengan hasil AC10.

Pemakaian: ~/venvs/personarec/bin/python scripts/build_demo.py
Keluaran (TIDAK untuk dipublikasikan sebelum izin tertulis GroupLens, D10/AC9):
  data/processed/demo/profiles.json, data/processed/demo/index.html
Buka lokal: ~/venvs/personarec/bin/python -m http.server -d data/processed/demo 8000
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec import demo as D  # noqa: E402
from personarec import hybrid as H  # noqa: E402
from personarec import quiz_levels as QL  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
MODEL = PROC / "hybrid_v6" / "ranker_k0_personality_42.txt"
MANIFEST = ROOT / "configs" / "hybrid_frozen.json"
AC10_RESULTS = PROC / "results_ac10_v6.json"
PAGE = ROOT / "demo" / "index.html"
OUT_DIR = PROC / "demo"
SEG, MODE = "k0", "personality"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    t0 = time.time()
    man = H.verify_frozen(MANIFEST, ROOT)
    log(f"guard lolos: {len(man['artifact_sha256'])} hash, file beku ter-commit, working tree bersih")
    if not AC10_RESULTS.exists():
        log("hasil AC10 tidak ada; tingkat kuis tidak bisa dicek. Berhenti.")
        return 1
    from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file
    for name in ("personality-data.csv", "ratings.csv", "movies.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            log(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1

    import lightgbm as lgb

    from personarec.evaluation import training_ratings
    from personarec.quiz import personality_map
    from personarec.split import load_frozen_split

    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    tr = training_ratings(split)
    catalog = set(ratings["movieId"])
    del ratings, split
    pers, _ = load_personality(RAW / "personality-data.csv")
    train_users = sorted(tr["userid"].unique())
    pmap = personality_map(pers, train_users)
    levels = QL.fit_levels(np.vstack([pmap[u] for u in train_users]), 3)
    want = json.loads(AC10_RESULTS.read_text())["levels"]["3_levels"]
    if levels.summary() != want:
        log("tingkat kuis tidak sama dengan hasil AC10. Berhenti; perlu dijelaskan.")
        return 1
    log(f"tingkat kuis sama persis dengan AC10 ({len(train_users)} pengguna latih)")

    emb = np.load(PROC / "movie_emb_d13.npy")
    emb_ids = np.load(PROC / "movie_emb_d13_ids.npy")
    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "title", "genres"])
    gens = H.Generators(emb, emb_ids, movies).fit(tr, catalog, {MODE: pmap})

    profiles = D.all_profiles(levels)
    pid = {k: f"profile_{k}" for k in profiles}
    if set(pid.values()) & set(pmap):
        raise AssertionError("id profil bentrok dengan userid")
    # tetangga kuis dan z-score tetap dari pengguna latih; profil hanya ditambahkan ke peta untuk dibaca
    gens.pmaps = {MODE: {**pmap, **{pid[k]: v for k, v in profiles.items()}}}
    queries = [H.Query(pid[k], [], frozenset(), {}) for k in sorted(profiles)]
    frame = H.build_groups(gens, queries, SEG, (MODE,))[MODE]
    booster = lgb.Booster(model_file=str(MODEL))
    ranked = H.rank(frame, booster, H.features(SEG, MODE))
    hybrid = {k: ranked[pid[k]] for k in profiles}
    popularity = gens.pop.recommend(frozenset(), 10)

    mv = movies.set_index("movieId")
    used = sorted({m for ids in hybrid.values() for m in ids} | set(popularity))
    meta_movies, no_title = {}, 0
    for m in used:
        if m in mv.index:
            meta_movies[m] = (str(mv.at[m, "title"]), str(mv.at[m, "genres"]).replace("|", ", "))
        else:
            meta_movies[m] = (f"(title unavailable, movieId {m})", "")
            no_title += 1

    distinct = len({tuple(v) for v in hybrid.values()})
    overlap = float(np.mean([len(set(v) & set(popularity)) / 10 for v in hybrid.values()]))
    meta = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/demo.md (20 Des 2026)",
        "frozen_manifest_sha256": H.sha256_path(MANIFEST),
        "model": f"{MODEL.name} (frozen K = 0 ranker, seed 42)",
        "test_data_used": False,
        "n_profiles": len(hybrid), "distinct_hybrid_lists": distinct,
        "mean_overlap_with_popularity": overlap, "films_without_title": no_title,
        "not_for_publication": "Derived from Personality 2018; publish only with written GroupLens permission (D10, AC9).",
    }
    payload = D.demo_payload(levels, hybrid, popularity, meta_movies, meta)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "profiles.json").write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copyfile(PAGE, OUT_DIR / "index.html")

    print(f"\nprofil: {len(hybrid)}; daftar hybrid berbeda: {distinct}; "
          f"rata-rata overlap dengan popularity: {overlap:.2f}; film tanpa judul: {no_title}")
    log(f"selesai dalam {time.time() - t0:.0f} detik; keluaran di {OUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
