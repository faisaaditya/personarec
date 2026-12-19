"""Baseline (PRD: Pembanding). Saat ini: popularity."""

from __future__ import annotations

import numpy as np
import pandas as pd


class Popularity:
    """Skor = jumlah rating per film di data latih; seri dipecah movieId menaik
    (keputusan 19 Des 2026). Film katalog tanpa rating latih bernilai 0.

    Hanya ``fit`` yang membaca rating, dan hanya rating yang diberikan kepadanya;
    panggil dengan ``evaluation.training_ratings(split)``.
    """

    def fit(self, train: pd.DataFrame, catalog) -> "Popularity":
        counts = train.groupby("movieId").size()
        cat = np.array(sorted(set(catalog)), dtype=np.int64)
        extra = set(counts.index) - set(cat)
        if extra:
            raise ValueError(f"{len(extra)} film latih tidak ada di katalog")
        score = pd.Series(0, index=cat, dtype=np.int64)
        score.loc[counts.index] = counts.to_numpy()
        df = pd.DataFrame({"movieId": cat, "score": score.to_numpy()})
        self.ranking_ = df.sort_values(["score", "movieId"], ascending=[False, True], kind="mergesort")["movieId"].to_numpy()
        self.score_ = score
        return self

    def recommend(self, excluded, k: int = 10) -> list:
        """Top-k dari katalog, tanpa film di ``excluded`` (aturan 6 / D18).
        Sama untuk semua pengguna dan segmen (K = 0 dan K = 5)."""
        out = []
        for m in self.ranking_:
            if m not in excluded:
                out.append(int(m))
                if len(out) == k:
                    break
        return out
