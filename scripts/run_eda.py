"""Statistik deskriptif data latih (docs/eda.md, keputusan Faisa 22 Des 2026: "1 + 2").

Hanya data latih: rating pengguna hangat dengan t < T (``training_ratings``) dan skor
kepribadian pengguna hangat. Rating pengguna cold start dan rating hangat >= T tidak dipakai.
Keluaran hanya agregat, dicetak sebagai tabel Markdown; tidak ada userid atau baris data yang ditulis.

Pemakaian: ~/venvs/personarec/bin/python scripts/run_eda.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personarec.ac1 import GENRES, TRAITS  # noqa: E402
from personarec.data import PRD_INPUT_SHA256, load_personality, load_ratings_dedup, sha256_file  # noqa: E402
from personarec.evaluation import training_ratings  # noqa: E402
from personarec.split import load_frozen_split  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"


def table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def q(x, ps=(0, 0.25, 0.5, 0.75, 0.9, 1.0)):
    return [f"{v:g}" for v in np.quantile(np.asarray(x, dtype=float), ps)]


def main() -> int:
    for name in ("personality-data.csv", "movies.csv", "ratings.csv"):
        if sha256_file(RAW / name) != PRD_INPUT_SHA256[name]:
            print(f"hash {name} tidak cocok dengan PRD. Berhenti.")
            return 1
    ratings = load_ratings_dedup(RAW / "ratings.csv")
    split = load_frozen_split(PROC / "split_v6_frozen.csv", PROC / "split_v6_meta.json", ratings)
    tr = training_ratings(split)
    del ratings
    T = pd.Timestamp(split.T, unit="s")

    users, films = tr["userid"].nunique(), tr["movieId"].nunique()
    print("## Ukuran data latih\n")
    print(table(["Keterangan", "Nilai"], [
        ["Rating latih (hangat, t < T, setelah deduplikasi)", f"{len(tr):,}"],
        ["Pengguna dengan rating latih", f"{users:,}"],
        ["Film dengan rating latih", f"{films:,}"],
        ["Rentang waktu", f"{tr['timestamp'].min():%Y-%m-%d} sampai {tr['timestamp'].max():%Y-%m-%d} (T = {T:%Y-%m-%d})"],
        ["Kepadatan (rating / (pengguna × film))", f"{len(tr) / (users * films):.4%}"],
    ]))

    per_user = tr.groupby("userid").size()
    per_film = tr.groupby("movieId").size()
    print("\n## Rating per pengguna dan per film\n")
    print(table(["", "Min", "Q25", "Median", "Q75", "Q90", "Maks", "Rata-rata"], [
        ["Rating per pengguna", *q(per_user), f"{per_user.mean():.1f}"],
        ["Rating per film", *q(per_film), f"{per_film.mean():.1f}"],
    ]))

    counts = np.sort(per_film.to_numpy())[::-1]
    cum = np.cumsum(counts) / counts.sum()
    rows = []
    for frac in (0.01, 0.05, 0.10, 0.20):
        k = max(1, int(round(frac * len(counts))))
        rows.append([f"{frac:.0%} film terpopuler ({k:,} film)", f"{cum[k - 1]:.1%}"])
    print("\n## Long-tail popularitas film\n")
    print(table(["Kelompok film", "Porsi rating latih"], rows))
    print()
    print(table(["Film dengan", "Jumlah", "Porsi film"], [
        [f"1 rating", f"{(counts == 1).sum():,}", f"{(counts == 1).mean():.1%}"],
        [f"≤ 5 rating", f"{(counts <= 5).sum():,}", f"{(counts <= 5).mean():.1%}"],
        [f"≥ 100 rating", f"{(counts >= 100).sum():,}", f"{(counts >= 100).mean():.1%}"],
    ]))

    vc = tr["rating"].value_counts(normalize=True).sort_index()
    print("\n## Sebaran nilai rating\n")
    print(table(["Rating", *[f"{v:g}" for v in vc.index]], [["Porsi", *[f"{p:.1%}" for p in vc.to_numpy()]]]))
    print(f"\nRata-rata {tr['rating'].mean():.3f}, median {tr['rating'].median():g}, "
          f"simpangan baku {tr['rating'].std():.3f}.")

    yr = tr["timestamp"].dt.year.value_counts().sort_index()
    print("\n## Rating latih per tahun\n")
    print(table(["Tahun", "Rating", "Porsi"], [[y, f"{n:,}", f"{n / len(tr):.1%}"] for y, n in yr.items()]))

    movies = pd.read_csv(RAW / "movies.csv", usecols=["movieId", "genres"])
    g = tr[["movieId"]].merge(movies, on="movieId", how="left")
    known = g["genres"].notna()
    print("\n## Genre (rating latih yang filmnya ada di MovieLens 32M)\n")
    print(f"Rating latih yang filmnya ada di `movies.csv`: {known.mean():.1%}. "
          "Satu film bisa punya beberapa genre, jadi porsi dijumlah lebih dari 100%.\n")
    gs = g.loc[known, "genres"].str.split("|")
    rows = [[gen, f"{gs.map(lambda s, gen=gen: gen in s).mean():.1%}"] for gen in GENRES]
    rows.sort(key=lambda r: -float(r[1].rstrip("%")))
    print(table(["Genre", "Porsi rating latih"], rows))

    pers, _ = load_personality(RAW / "personality-data.csv")
    pers = pers[pers["userid"].isin(set(split.warm_users))]
    print(f"\n## Skor Big Five pengguna hangat (n = {len(pers):,}; skala 1–7)\n")
    rows = []
    for t in TRAITS:
        x = pers[t].astype(float)
        rows.append([t, f"{x.mean():.2f}", f"{x.std():.2f}", *q(x, (0, 0.25, 0.5, 0.75, 1.0))])
    print(table(["Sifat", "Rata-rata", "SB", "Min", "Q25", "Median", "Q75", "Maks"], rows))
    c = pers[list(TRAITS)].astype(float).corr(method="spearman")
    print("\nKorelasi Spearman antarsifat:\n")
    print(table(["", *TRAITS], [[a, *[f"{c.loc[a, b]:+.2f}" for b in TRAITS]] for a in TRAITS]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
