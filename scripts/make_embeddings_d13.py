"""Tahap offline GPU: embedding film D13 (docs/embedding_d13.md) dan pengukuran AC8.

Pemakaian: ~/venvs/personarec/bin/python scripts/make_embeddings_d13.py
Keluaran (tidak masuk git): data/processed/movie_emb_d13.npy (float32, L2-normal),
movie_emb_d13_ids.npy (movieId, urut), movie_emb_d13_meta.json.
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

from personarec import content as C  # noqa: E402
from personarec.data import PRD_INPUT_SHA256, load_ratings_dedup, sha256_file  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
AC8_LIMIT = 0.80
SANITY = {1: "Toy Story", 2571: "Matrix", 318: "Shawshank", 296: "Pulp Fiction", 260: "Star Wars IV", 4993: "LOTR Fellowship"}


def main() -> int:
    t0 = time.time()
    for name in ("movies.csv", "tags.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            print(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    T = json.loads((PROC / "split_v6_meta.json").read_text())["T_epoch_seconds"]
    catalog = sorted(set(load_ratings_dedup(RAW / "ratings.csv")["movieId"]))
    movies, tags = C.load_movies(RAW / "movies.csv"), C.load_tags(RAW / "tags.csv")

    texts = C.movie_texts(movies, tags, T, catalog)
    in32m = int(movies["movieId"].isin(catalog).sum())
    cov = {
        "catalog": len(catalog), "in_32m": in32m, "with_embedding": len(texts),
        "with_tags_lt_T": int((texts["n_tags"] > 0).sum()),
        "genre_only": int(((texts["n_tags"] == 0) & texts["has_genre"]).sum()),
        "tag_only": int((~texts["has_genre"]).sum()),
        "no_embedding_unmapped_d14": len(catalog) - in32m,
        "no_embedding_no_genre_no_tag": in32m - len(texts),
        "distinct_texts": int(texts["text"].nunique()),
    }
    print("Cakupan:", cov)

    # satu vektor per teks unik (perubahan 19 Des 2026, docs/embedding_d13.md)
    emb, info = C.embed_unique(texts["text"].tolist(), device="cuda", batch_size=256)
    _, inv = np.unique(emb, axis=0, return_inverse=True)
    n_vec = int(inv.max() + 1)
    if n_vec != cov["distinct_texts"]:
        print(f"Vektor berbeda {n_vec} != teks unik {cov['distinct_texts']}. Berhenti.")
        return 1
    used = max(info["vram_peak_reserved_mib"], info["vram_device_used_by_stage_mib"])
    ac8 = {"available_mib": info["vram_free_before_mib"], "peak_mib": used,
           "ratio": used / info["vram_free_before_mib"], "limit": AC8_LIMIT}
    ac8["pass"] = ac8["ratio"] <= AC8_LIMIT
    print(f"AC8: puncak {used:.0f} MiB dari {ac8['available_mib']:.0f} MiB tersedia = {ac8['ratio']:.1%} "
          f"({'lulus' if ac8['pass'] else 'GAGAL'}); torch allocated {info['vram_peak_allocated_mib']:.0f} MiB")

    # cek: norma, CPU vs GPU
    norms = np.linalg.norm(emb, axis=1)
    cpu, _ = C.embed_unique(texts["text"].tolist()[:64], device="cpu", batch_size=64)
    cpu_gpu_min_cos = float((cpu * emb[:64]).sum(axis=1).min())
    print(f"Norma [{norms.min():.6f}, {norms.max():.6f}]; cos CPU vs GPU minimum (64 film): {cpu_gpu_min_cos:.6f}; "
          f"teks terpotong: {info['n_truncated']}")

    ids = texts["movieId"].to_numpy()
    title = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "title"]).set_index("movieId")["title"]
    sanity = {}
    for mid, name in SANITY.items():
        if mid not in set(ids):
            continue
        nn = C.nearest(emb, ids, mid, k=5)
        sanity[name] = [(int(r.movieId), title.get(r.movieId, "?"), round(float(r.sim), 3)) for r in nn.itertuples()]
        print(f"\n{title[mid]}  [{texts.set_index('movieId').loc[mid, 'text'][:110]}...]")
        for m, t_, s in sanity[name]:
            print(f"   {s:.3f}  {t_}")

    PROC.mkdir(exist_ok=True)
    np.save(PROC / "movie_emb_d13.npy", emb)
    np.save(PROC / "movie_emb_d13_ids.npy", ids)
    meta = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions": "docs/embedding_d13.md (19 Des 2026)",
        "model": C.MODEL_ID, "revision": C.MODEL_REVISION, "dim": int(emb.shape[1]),
        "T_epoch_seconds": T, "max_tags": C.MAX_TAGS, "max_tokens": C.MAX_TOKENS,
        "input_sha256": {n: PRD_INPUT_SHA256[n] for n in ("movies.csv", "tags.csv")},
        "coverage": cov, "embed_info": info, "ac8": ac8,
        "checks": {"norm_min": float(norms.min()), "norm_max": float(norms.max()), "cpu_gpu_min_cos_64": cpu_gpu_min_cos,
                   "distinct_vectors": n_vec, "one_vector_per_text": True},
        "sanity_neighbors": sanity, "seconds": round(time.time() - t0, 1),
        "versions": {"torch": __import__("torch").__version__, "transformers": __import__("transformers").__version__},
    }
    (PROC / "movie_emb_d13_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"\nDisimpan {emb.shape} ke data/processed/. Waktu {time.time() - t0:.0f} detik.")
    return 0 if ac8["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
