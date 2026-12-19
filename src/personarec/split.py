"""Split v6 (dibekukan), sesuai PRD v8 bagian "Split dan titik prediksi".

Aturan:
1. Pengguna eligible: >= 15 rating.
2. 20% cold start (364 dari 1.819), dipilih acak dengan seed 42. Cara pemilihan
   tidak tertulis di PRD v8; cara di ``select_cold_users`` direkonstruksi dari
   kecocokan angka (lihat docs/split_v6.md). Sisanya pengguna hangat.
3. Urutan rating: (timestamp, movieId) menaik, sort stabil.
4. T = kuantil 80% timestamp semua rating pengguna hangat (hanya timestamp).
   Latih hangat: t < T. Uji hangat: 5 rating terakhir dengan t >= T.
   Pengguna hangat yang diuji wajib punya minimal satu rating latih.
5. Cold start: uji = 5 rating terakhir; konteks K=5 = 5 rating pertama.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 42
MIN_RATINGS = 15
COLD_FRACTION = 0.2
T_QUANTILE = 0.8
N_TEST = 5
N_CONTEXT = 5
RELEVANT_THRESHOLD = 4.0

# Label dan format split_v6_frozen.csv; format ini mereproduksi hash PRD v8
# (cff0a085...): kolom userid,segment; baris "cold" dulu lalu "warm", masing-masing
# urut userid menaik; tanpa index; akhir baris "\n"; UTF-8.
SEGMENT_COLD = "cold"
SEGMENT_WARM = "warm"


def sort_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Urutkan per pengguna dengan (t, movieId) menaik. Sort stabil (mergesort),
    sehingga baris kembar identik tetap dalam urutan file."""
    return ratings.sort_values(["userid", "t", "movieId"], kind="mergesort").reset_index(drop=True)


def eligible_users(ratings: pd.DataFrame, min_ratings: int = MIN_RATINGS) -> np.ndarray:
    """Userid dengan >= min_ratings rating, diurutkan menaik (urutan string)."""
    counts = ratings.groupby("userid").size()
    return np.array(sorted(counts.index[counts >= min_ratings]), dtype=object)


def n_cold_users(n_eligible: int, fraction: float = COLD_FRACTION) -> int:
    return int(round(n_eligible * fraction))


def select_cold_users(userids, n_cold: int, seed: int = SEED) -> np.ndarray:
    """Pilih pengguna cold start.

    Cara (direkonstruksi, disetujui 19 Des 2026): userid diurutkan menaik, lalu
    ``np.random.default_rng(seed).choice(n, n_cold, replace=False)``. Urutan
    keluaran mengikuti urutan pilihan generator.
    """
    ids = np.array(sorted(userids), dtype=object)
    idx = np.random.default_rng(seed).choice(len(ids), n_cold, replace=False)
    return ids[idx]


def compute_T(warm_ratings: pd.DataFrame, q: float = T_QUANTILE) -> int:
    """Kuantil q (interpolasi linear) atas detik epoch; dibulatkan ke bawah ke detik.
    Hanya kolom ``t`` yang dibaca."""
    return int(np.floor(np.quantile(warm_ratings["t"].to_numpy(dtype=np.int64), q)))


@dataclass(frozen=True)
class Split:
    cold_users: np.ndarray          # urutan pilihan generator
    warm_users: np.ndarray          # urut menaik
    T: int                          # detik epoch
    warm_train: pd.DataFrame        # rating hangat dengan t < T
    warm_test: pd.DataFrame         # 5 terakhir dengan t >= T, hanya pengguna yang punya latih
    warm_test_no_train: pd.DataFrame  # uji dari pengguna hangat tanpa rating latih (dikeluarkan)
    cold_context: pd.DataFrame      # 5 pertama per pengguna cold start (K=5)
    cold_test: pd.DataFrame         # 5 terakhir per pengguna cold start

    def segments(self) -> pd.DataFrame:
        """Tabel userid -> segmen dalam urutan berkas beku: segmen ("cold" < "warm"),
        lalu userid menaik."""
        df = pd.DataFrame(
            {
                "userid": np.concatenate([self.cold_users, self.warm_users]),
                "segment": [SEGMENT_COLD] * len(self.cold_users) + [SEGMENT_WARM] * len(self.warm_users),
            }
        )
        return df.sort_values(["segment", "userid"], kind="mergesort").reset_index(drop=True)


def build_split(ratings: pd.DataFrame, seed: int = SEED, cold_users=None) -> Split:
    """Bangun split v6 dari rating MENTAH (tanpa deduplikasi): pilih pengguna dan hitung T.

    Hanya dipakai untuk membuat/memeriksa ulang berkas beku. Pelatihan dan evaluasi
    memakai ``load_frozen_split`` + ``apply_split`` pada rating yang sudah dideduplikasi,
    karena T yang dihitung ulang setelah deduplikasi akan bergeser.
    ``cold_users`` hanya untuk audit (membandingkan cara pemilihan lain).
    """
    elig = eligible_users(ratings)
    if cold_users is None:
        cold = select_cold_users(elig, n_cold_users(len(elig)), seed)
    else:
        cold = np.asarray(cold_users, dtype=object)
    cold_set = set(cold)
    warm = np.array([u for u in elig if u not in cold_set], dtype=object)
    w = ratings.loc[ratings["userid"].isin(set(warm))]
    return apply_split(ratings, cold, warm, compute_T(w))


def apply_split(ratings: pd.DataFrame, cold_users, warm_users, T: int) -> Split:
    """Terapkan segmen dan T yang sudah ditetapkan ke rating (tanpa menghitung ulang apa pun)."""
    cold = np.asarray(cold_users, dtype=object)
    warm = np.asarray(warm_users, dtype=object)
    cold_set = set(cold)
    r = sort_ratings(ratings[ratings["userid"].isin(cold_set | set(warm))])
    is_cold = r["userid"].isin(cold_set)
    w, c = r.loc[~is_cold], r.loc[is_cold]

    warm_train = w.loc[w["t"] < T]
    post = w.loc[w["t"] >= T]
    test_all = post.groupby("userid", sort=False).tail(N_TEST)
    has_train = test_all["userid"].isin(set(warm_train["userid"]))

    return Split(
        cold_users=cold,
        warm_users=warm,
        T=int(T),
        warm_train=warm_train.reset_index(drop=True),
        warm_test=test_all.loc[has_train].reset_index(drop=True),
        warm_test_no_train=test_all.loc[~has_train].reset_index(drop=True),
        cold_context=c.groupby("userid", sort=False).head(N_CONTEXT).reset_index(drop=True),
        cold_test=c.groupby("userid", sort=False).tail(N_TEST).reset_index(drop=True),
    )


def load_frozen_split(frozen_csv, meta_json, ratings: pd.DataFrame) -> Split:
    """Split untuk pelatihan dan evaluasi: segmen dan T dibaca dari berkas beku.

    Hash berkas beku dicek terhadap meta dan PRD v8; ``ratings`` sebaiknya hasil
    ``load_ratings_dedup``. Tidak ada pemilihan ulang pengguna dan T tidak dihitung ulang.
    """
    import json
    from pathlib import Path

    from personarec.data import PRD_SPLIT_SHA256, sha256_file

    meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
    h = sha256_file(frozen_csv)
    if h != meta["split_file"]["sha256"] or h != PRD_SPLIT_SHA256:
        raise ValueError(f"hash {frozen_csv} ({h}) tidak sama dengan meta/PRD v8")
    seg = read_frozen_segments(frozen_csv)
    cold = seg.loc[seg["segment"] == SEGMENT_COLD, "userid"].to_numpy(dtype=object)
    warm = seg.loc[seg["segment"] == SEGMENT_WARM, "userid"].to_numpy(dtype=object)
    if len(cold) + len(warm) != len(seg):
        raise ValueError("label segmen tidak dikenal di berkas beku")
    return apply_split(ratings, cold, warm, int(meta["T_epoch_seconds"]))


def frozen_csv_bytes(segments: pd.DataFrame) -> bytes:
    """Serialisasi kanonik split_v6_frozen.csv."""
    return segments[["userid", "segment"]].to_csv(index=False, lineterminator="\n").encode("utf-8")


def read_frozen_segments(path) -> pd.DataFrame:
    """Baca split_v6_frozen.csv (userid, segment) apa adanya."""
    return pd.read_csv(path, dtype=str)


def _n_eligible(test: pd.DataFrame, seen: set | None = None) -> int:
    rel = test["rating"] >= RELEVANT_THRESHOLD
    if seen is not None:
        rel &= test["movieId"].isin(seen)
    return int(test.loc[rel, "userid"].nunique())


def split_stats(split: Split) -> dict:
    """Angka di tabel "Hasil pembekuan split" PRD v8."""
    seen = set(split.warm_train["movieId"])
    n_warm = len(split.warm_users)
    warm_with_post = split.warm_test["userid"].nunique() + split.warm_test_no_train["userid"].nunique()
    wt, ct = split.warm_test, split.cold_test
    return {
        "eligible_users": len(split.cold_users) + n_warm,
        "cold_users": len(split.cold_users),
        "warm_users": n_warm,
        "T": str(pd.to_datetime(split.T, unit="s")),
        "warm_without_rating_ge_T": n_warm - warm_with_post,
        "warm_with_rating_ge_T": warm_with_post,
        "warm_with_train_history": int(wt["userid"].nunique()),
        "warm_test_without_train": int(split.warm_test_no_train["userid"].nunique()),
        "warm_eligible_all_items": _n_eligible(wt),
        "warm_eligible_seen_items": _n_eligible(wt, seen),
        "cold_eligible_all_items": _n_eligible(ct),
        "cold_eligible_seen_items": _n_eligible(ct, seen),
        "cold_test_rows": len(ct),
        "cold_test_rows_ge_T": int((ct["t"] >= split.T).sum()),
        "cold_test_rows_lt_T": int((ct["t"] < split.T).sum()),
        "cold_test_rows_unseen": int((~ct["movieId"].isin(seen)).sum()),
        "warm_test_rows": len(wt),
        "warm_test_rows_unseen": int((~wt["movieId"].isin(seen)).sum()),
    }
