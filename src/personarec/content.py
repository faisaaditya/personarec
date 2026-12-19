"""Embedding film dari genre dan tag (D13, D14; keputusan 19 Des 2026, docs/embedding_d13.md).

- Teks: genre (movies.csv 32M) dan maksimal 20 tag teratas per film dari tags.csv 32M
  dengan timestamp < T. Tanpa judul, tanpa tahun.
- Film tanpa pemetaan ke 32M (D14), dan film tanpa genre maupun tag < T, tidak diberi embedding.
- Model: sentence-transformers/all-MiniLM-L6-v2 (revisi dipatok), mean pooling dengan
  attention mask, maksimal 256 token, normalisasi L2. Tanpa fine-tuning.

torch dan transformers hanya diimpor di fungsi yang membutuhkannya, supaya modul lain
dan tes teks tetap berjalan tanpa GPU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_TOKENS = 256
MAX_TAGS = 20
NO_GENRE = "(no genres listed)"


def load_movies(path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["movieId", "genres"])


def load_tags(path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["userId", "movieId", "tag", "timestamp"])


def top_tags(tags: pd.DataFrame, T: int, max_tags: int = MAX_TAGS) -> pd.Series:
    """movieId -> list tag (huruf kecil, dipangkas), hanya timestamp < T.

    Urutan: jumlah pengguna berbeda yang memberi tag itu pada film itu (menurun),
    seri dipecah abjad. Dipotong ``max_tags``.
    """
    t = tags.loc[tags["timestamp"] < T, ["userId", "movieId", "tag"]].copy()
    t["tag"] = t["tag"].astype(str).str.strip().str.lower()
    t = t[t["tag"] != ""]
    cnt = t.drop_duplicates(["userId", "movieId", "tag"]).groupby(["movieId", "tag"]).size().rename("n").reset_index()
    cnt = cnt.sort_values(["movieId", "n", "tag"], ascending=[True, False, True], kind="mergesort")
    return cnt.groupby("movieId").head(max_tags).groupby("movieId")["tag"].agg(list)


def movie_texts(movies: pd.DataFrame, tags: pd.DataFrame, T: int, catalog) -> pd.DataFrame:
    """Teks per film katalog yang bisa diberi embedding. Kolom: movieId, text, has_genre, n_tags.
    Diurutkan menurut movieId."""
    cat = set(int(m) for m in catalog)
    m = movies[movies["movieId"].isin(cat)].set_index("movieId")["genres"]
    tt = top_tags(tags[tags["movieId"].isin(cat)], T)
    rows = []
    for mid in sorted(set(m.index)):
        g = m[mid]
        genres = [] if g == NO_GENRE else g.split("|")
        tl = tt.get(mid, [])
        if not genres and not tl:
            continue
        parts = []
        if genres:
            parts.append("Genres: " + ", ".join(genres) + ".")
        if tl:
            parts.append("Tags: " + ", ".join(tl) + ".")
        rows.append((int(mid), " ".join(parts), bool(genres), len(tl)))
    return pd.DataFrame(rows, columns=["movieId", "text", "has_genre", "n_tags"])


def mean_pool(last_hidden, attention_mask):
    """Rata-rata token dengan attention mask (sama dengan konfigurasi pooling model)."""
    import torch

    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


def embed_texts(texts, device: str = "cuda", batch_size: int = 256) -> tuple[np.ndarray, dict]:
    """Embedding L2-normal (float32). Mengembalikan (matriks, info: jumlah teks terpotong, VRAM)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    info = {"device": device, "batch_size": batch_size, "dtype": "float32", "max_tokens": MAX_TOKENS}
    if device == "cuda":
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        info.update(vram_free_before_mib=free / 2**20, vram_total_mib=total / 2**20)
        torch.cuda.reset_peak_memory_stats()
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(device).eval()

    texts = list(texts)
    n_trunc = sum(len(ids) > MAX_TOKENS for ids in tok(texts, add_special_tokens=True)["input_ids"])
    out = []
    with torch.inference_mode():
        for s in range(0, len(texts), batch_size):
            enc = tok(texts[s:s + batch_size], padding=True, truncation=True, max_length=MAX_TOKENS,
                      return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            e = torch.nn.functional.normalize(mean_pool(h, enc["attention_mask"]), p=2, dim=1)
            out.append(e.float().cpu().numpy())
    info["n_truncated"] = int(n_trunc)
    if device == "cuda":
        free_end, _ = torch.cuda.mem_get_info()
        info.update(vram_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    vram_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                    # pemakaian tingkat perangkat di akhir tahap (termasuk konteks CUDA dan cache)
                    vram_device_used_by_stage_mib=(info["vram_free_before_mib"] * 2**20 - free_end) / 2**20)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(out).astype(np.float32), info


def embed_unique(texts, embed_fn=None, **kw) -> tuple[np.ndarray, dict]:
    """Embedding per film dengan satu vektor per teks unik (perubahan 19 Des 2026).

    Setiap teks unik di-embed sekali (urutan kemunculan pertama), lalu vektornya dipakai
    untuk semua film dengan teks itu. Tanpa ini, teks identik di batch GPU berbeda bisa
    mendapat vektor yang berbeda ~1e-8, sehingga seri tidak dipecah movieId.
    ``embed_fn`` default ``embed_texts``; ``kw`` diteruskan kepadanya.
    """
    texts = pd.Series(list(texts), dtype=object)
    codes, uniq = pd.factorize(texts, sort=False)
    fn = embed_texts if embed_fn is None else embed_fn
    u_emb, info = fn(list(uniq), **kw)
    info = dict(info, n_texts=int(len(texts)), n_unique_texts=int(len(uniq)))
    return u_emb[codes], info


def nearest(emb: np.ndarray, ids: np.ndarray, query, k: int = 10) -> pd.DataFrame:
    """Tetangga terdekat eksak (cosine = inner product, vektor L2-normal).
    Seri: kemiripan menurun lalu movieId menaik. Film query tidak diikutkan."""
    ids = np.asarray(ids)
    qi = int(np.flatnonzero(ids == query)[0])
    s = emb @ emb[qi]
    df = pd.DataFrame({"movieId": ids, "sim": s}).drop(index=qi)
    return df.sort_values(["sim", "movieId"], ascending=[False, True], kind="mergesort").head(k).reset_index(drop=True)


class ContentRecommender:
    """Kandidat konten dari embedding D13 (keputusan 19 Des 2026, docs/content_candidates.md).

    - Profil = rata-rata embedding N film terakhir riwayat yang punya embedding (bobot
      biner), lalu dinormalisasi L2. Film tanpa embedding dilewati. ``n_history=None``
      berarti semua film riwayat.
    - Skor = cosine (inner product) dengan semua film ber-embedding; film tanpa
      embedding tidak pernah jadi kandidat. Seri: skor menurun lalu movieId menaik.
    - Pengguna tanpa profil, atau daftar yang kurang dari n, diisi urutan popularity
      dari data fit (``fit``), dan jumlahnya dikembalikan.

    Riwayat harus urut waktu (lama -> baru), seperti ``evaluation.history_from``.
    Hanya ``fit`` yang membaca rating (untuk pengisi popularity).
    """

    def __init__(self, emb: np.ndarray, ids, n_history: int | None = None):
        ids = np.asarray(ids, dtype=np.int64)
        if emb.ndim != 2 or len(emb) != len(ids):
            raise ValueError("bentuk embedding dan ids tidak cocok")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("movieId ganda di ids")
        order = np.argsort(ids, kind="stable")                # urut movieId menaik
        self.ids_ = ids[order]
        self.emb_ = np.ascontiguousarray(emb[order], dtype=np.float64)
        self.pos_ = {int(m): i for i, m in enumerate(self.ids_)}
        self.n_history = n_history

    def fit(self, train: pd.DataFrame, catalog) -> "ContentRecommender":
        from personarec.baselines import Popularity

        extra = set(self.ids_.tolist()) - set(catalog)
        if extra:
            raise ValueError(f"{len(extra)} film ber-embedding tidak ada di katalog")
        self.popularity_ = Popularity().fit(train, catalog)
        return self

    def set_n_history(self, n: int | None) -> "ContentRecommender":
        if n is not None and n < 1:
            raise ValueError(n)
        self.n_history = n
        return self

    def profile(self, history) -> np.ndarray | None:
        pos = [self.pos_[m] for m in history if m in self.pos_]
        if self.n_history is not None:
            pos = pos[-self.n_history:]
        if not pos:
            return None
        p = self.emb_[pos].mean(axis=0)
        norm = np.linalg.norm(p)
        return p / norm if norm > 0 else None

    def recommend(self, history, excluded, n: int = 10) -> tuple[list, int]:
        """(top-n, jumlah film pengisi dari popularity)."""
        out = []
        p = self.profile(history)
        if p is not None:
            # einsum: hasil per baris tidak bergantung posisi baris (matmul BLAS bisa
            # berbeda ~1e-16 untuk vektor identik), sehingga seri dipecah movieId.
            s = np.einsum("ij,j->i", self.emb_, p)
            order = np.lexsort((self.ids_, -s))               # kunci terakhir = utama
            for i in order:
                m = int(self.ids_[i])
                if m not in excluded:
                    out.append(m)
                    if len(out) == n:
                        break
        n_fill = 0
        if len(out) < n:
            taken = set(out) | set(excluded)
            for m in self.popularity_.ranking_:
                if m not in taken:
                    out.append(int(m))
                    n_fill += 1
                    if len(out) == n:
                        break
        return out, n_fill
