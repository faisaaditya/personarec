"""Pemuatan data mentah Personality 2018 dan MovieLens 32M.

File Personality 2018 memakai spasi setelah koma dan nama kolom dengan spasi
(misalnya ``useri``, ``tstamp ``), jadi semua kolom dibersihkan di sini.
``load_ratings`` mengembalikan rating mentah (dipakai untuk membuat ulang split v6
yang beku). Pelatihan dan evaluasi memakai ``load_ratings_dedup``: satu baris per
pasangan (userid, movieId), keputusan Faisa 19 Des 2026.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

EPOCH = pd.Timestamp("1970-01-01")

# Hash SHA-256 input, sesuai PRD v8 bagian "Hash berkas input".
PRD_INPUT_SHA256 = {
    "ratings.csv": "cd40bfe697aa6051f2184be2b28fe679a5f44aa5122e7e6d1a28a582ff8e3ddf",
    "personality-data.csv": "fe80b236b114ced34aff704f22e9adac20fe41cf947d357208456f40950f14f3",
    "movies.csv": "b37ca1abc7798de741138ed252b62f69f7e37c84b8a8fab1b82d409b4c6c5cc2",
    "tags.csv": "c52e458a89b9deee410f50813e7a64491fbe92a6f07b5c4b58e64c0b3cc95b89",
}
PRD_SPLIT_SHA256 = "cff0a085c56e500c0d72b7b4be1734b3d45ecf3d341641caf08d7d6d567aef65"


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_ratings(path: str | Path) -> pd.DataFrame:
    """Kolom keluaran: userid, movieId, rating, timestamp (datetime), t (detik epoch, int64).

    Urutan baris file dipertahankan (tidak diurutkan di sini).
    """
    df = _read(path).rename(columns={"useri": "userid", "movie_id": "movieId", "tstamp": "timestamp"})
    df["userid"] = df["userid"].astype(str).str.strip()
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(str).str.strip(), format="%Y-%m-%d %H:%M:%S")
    df["t"] = ((df["timestamp"] - EPOCH) // pd.Timedelta(seconds=1)).astype("int64")
    df["movieId"] = df["movieId"].astype("int64")
    df["rating"] = df["rating"].astype("float64")
    return df[["userid", "movieId", "rating", "timestamp", "t"]]


def load_personality(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Muat file kepribadian; simpan baris pertama per userid (PRD: Edge cases, Q4).

    Mengembalikan (dataframe tanpa duplikat, ringkasan duplikat).
    """
    raw = _read(path)
    raw["userid"] = raw["userid"].astype(str).str.strip()
    extra = raw["userid"].duplicated(keep="first")
    identical = raw.duplicated(keep="first")
    dup_users = raw.loc[raw["userid"].duplicated(keep=False)]
    differing_users = int((dup_users.drop_duplicates().groupby("userid").size() > 1).sum())
    summary = {
        "rows": int(len(raw)),
        "unique_userid": int(raw["userid"].nunique()),
        "extra_rows": int(extra.sum()),
        "extra_rows_fully_identical": int(identical.sum()),
        "userid_with_differing_rows": differing_users,
    }
    return raw.loc[~extra].reset_index(drop=True), summary


def dedup_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per (userid, movieId); baris pertama menurut urutan file dipertahankan.

    Keputusan 19 Des 2026 berlaku karena semua kembaran identik penuh. Jika ada
    kembaran dengan rating atau waktu berbeda, fungsi ini menolak (ValueError),
    karena pilihan baris saat itu bukan lagi tanpa konsekuensi.
    """
    key = ["userid", "movieId"]
    twins = ratings.loc[ratings.duplicated(key, keep=False)]
    if len(twins):
        g = twins.groupby(key)
        if (g["rating"].nunique() > 1).any() or (g["t"].nunique() > 1).any():
            raise ValueError("ada kembaran (userid, movieId) dengan rating atau waktu berbeda")
    return ratings.drop_duplicates(key, keep="first").reset_index(drop=True)


def load_ratings_dedup(path: str | Path) -> pd.DataFrame:
    """Rating untuk pelatihan dan evaluasi: ``load_ratings`` lalu ``dedup_ratings``."""
    return dedup_ratings(load_ratings(path))
