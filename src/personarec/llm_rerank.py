"""Reranker LLM top-20 -> top-10, skor pointwise ya/tidak (keputusan 21 Des 2026, docs/llm_rerank_feasibility.md).

Qwen3.5-2B (bagian teks, bf16, non-thinking) membaca SATU prompt pendek per film kandidat: skor
Big Five, konteks K = 5 dengan rating, dan satu film. Skor film = log P("Yes") yang dinormalisasi
atas token "Yes" dan "No" di posisi terakhir (satu forward pass, tanpa generate). Dua logit itu
dihitung dalam float32 dari hidden state terakhir x baris bobot Yes/No (keputusan 21 Des 2026,
"Pilih 2"): logit bf16 membuat banyak skor seri. Tidak ada label
posisi, jadi tidak ada bias posisi (alasan perubahan dari skor listwise A-T: smoke test 21 Des 2026).
Urutan akhir: skor LLM menurun; seri dipecah peringkat hybrid. Batch dibekukan di 4.

Modul ini terpisah dari modul yang di-hash di configs/hybrid_frozen.json. Fungsi prompt dan skor
murni (tanpa torch); torch dan transformers hanya diimpor saat model dimuat.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from personarec.quiz import TRAITS

MODEL_ID = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
WEIGHTS_FILE = "model.safetensors-00001-of-00001.safetensors"
WEIGHTS_SHA256 = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
ANSWERS = ("Yes", "No")
K_IN, K_OUT = 20, 10
BATCH_SIZE = 4
DTYPE = "bfloat16"
PREFLIGHT_GIB = 5.0
SCORING = "pointwise yes/no"
ANSWER_LOGITS_DTYPE = "float32"            # hanya proyeksi 2 baris Yes/No; sisa model bf16
LLM_MODES = ("llm", "llm_placebo")          # sifat asli / sifat placebo (permutasi seed) di prompt

TEMPLATE = (
    "A user has these Big Five personality scores (scale 1-7): {traits}.\n"
    "{context}"
    "Candidate movie: {movie}\n"
    "Would this user enjoy this movie? Answer Yes or No."
)
CONTEXT_HEADER = "Movies this user has rated (scale 0.5-5):\n"
NO_CONTEXT = "This user has not rated any movies yet.\n"
TEMPLATE_SHA256 = "ed66d285c91969345fdc2ad1391150a9e12537c4291a57e88e60ed44fe2c1385"  # = template_sha256(); dites


def template_sha256() -> str:
    """Hash template beserta potongan tetapnya; berubah jika satu karakter prompt berubah."""
    blob = "\x1f".join([TEMPLATE, CONTEXT_HEADER, NO_CONTEXT, *ANSWERS])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- prompt

def _film(title: str, genres: str) -> str:
    g = "" if genres in (None, "", "(no genres listed)") else ", ".join(str(genres).split("|"))
    return f"{title} ({g})" if g else str(title)


def build_prompt(traits, context, candidate) -> str:
    """``traits``: 5 skor mentah urut ``TRAITS``; ``context``: [(judul, genre, rating)] (K = 5, boleh
    kosong); ``candidate``: (judul, genre) satu film."""
    traits = [float(x) for x in traits]
    if len(traits) != len(TRAITS):
        raise ValueError("perlu 5 skor sifat")
    t = ", ".join(f"{name.replace('_', ' ')} {v:.1f}" for name, v in zip(TRAITS, traits))
    if context:
        ctx = CONTEXT_HEADER + "".join(f"- {_film(ti, g)}: {float(r):.1f}\n" for ti, g, r in context)
    else:
        ctx = NO_CONTEXT
    return TEMPLATE.format(traits=t, context=ctx, movie=_film(*candidate))


def film_info(movies) -> dict:
    """movieId -> (judul, genre) dari movies.csv."""
    return {int(m): (t, g) for m, t, g in zip(movies["movieId"], movies["title"], movies["genres"])}


def make_prompts(traits, context, candidate_ids, info: dict) -> list:
    """Satu prompt per kandidat (tepat ``K_IN``, urutan peringkat hybrid). ``context``: [(movieId,
    rating)] urut waktu; film tanpa metadata ditulis 'Unknown title'."""
    if len(candidate_ids) != K_IN:
        raise ValueError(f"perlu tepat {K_IN} kandidat")

    def get(m):
        return info.get(int(m), ("Unknown title", ""))
    ctx = [(*get(m), r) for m, r in context]
    return [build_prompt(traits, ctx, get(m)) for m in candidate_ids]


def check_prompt_inputs(context_ids, candidate_ids, targets, excluded) -> None:
    """Pengaman kebocoran: konteks tidak memuat film target; kandidat unik, tepat K_IN, dan tidak
    memuat film yang dikeluarkan (D18). Film target hanya boleh muncul sebagai kandidat tanpa rating."""
    if set(context_ids) & set(targets):
        raise AssertionError("konteks memuat film target")
    if len(candidate_ids) != K_IN or len(set(candidate_ids)) != K_IN:
        raise AssertionError("kandidat harus tepat 20 film unik")
    if set(candidate_ids) & set(excluded):
        raise AssertionError("kandidat memuat film yang dikeluarkan")


# ---------------------------------------------------------------- skor dan urutan

def yes_scores(yes_no_logits) -> np.ndarray:
    """log P(Yes) dinormalisasi atas {Yes, No}; baris = prompt, kolom = (Yes, No)."""
    x = np.asarray(yes_no_logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("perlu logit (Yes, No) per prompt")
    return x[:, 0] - np.logaddexp(x[:, 0], x[:, 1])


def answer_logits(hidden, weight_rows):
    """Logit jawaban float32: hidden state terakhir [n, d] x baris bobot lm_head [2, d]^T.
    Input boleh bf16; keduanya dinaikkan ke float32 sebelum perkalian."""
    return hidden.float() @ weight_rows.float().T


def rerank(candidate_ids, scores, k: int = K_OUT) -> list:
    """Top-k: skor LLM menurun; seri dipecah peringkat hybrid (posisi di ``candidate_ids``)."""
    s = np.asarray(scores, dtype=np.float64)
    if len(candidate_ids) != len(s):
        raise ValueError("panjang kandidat dan skor berbeda")
    order = np.lexsort((np.arange(len(s)), -s))
    return [int(candidate_ids[i]) for i in order[:k]]


def batches(n: int, bs: int = BATCH_SIZE) -> list:
    """Potongan indeks [awal, akhir) dengan ukuran batch beku."""
    if bs != BATCH_SIZE:
        raise ValueError(f"ukuran batch dibekukan di {BATCH_SIZE}")
    return [(s, min(s + bs, n)) for s in range(0, n, bs)]


# ---------------------------------------------------------------- pengaman lingkungan

def check_not_started(*paths) -> None:
    """Run sekali: berhenti jika hasil atau penanda mulai sudah ada."""
    for p in paths:
        if Path(p).exists():
            raise RuntimeError(f"{Path(p).name} sudah ada: run tidak boleh diulang")


def cuda_preflight(gib: float = PREFLIGHT_GIB) -> None:
    """Pastikan alokasi CUDA >= ``gib`` benar-benar bisa (di WSL2 bisa gagal jauh di bawah VRAM
    kosong jika RAM Windows penuh; docs/llm_rerank_feasibility.md)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia")
    blocks = []
    try:
        for _ in range(int(gib * 2)):
            blocks.append(torch.empty(512 * 2**20, dtype=torch.uint8, device="cuda"))
    except torch.OutOfMemoryError as e:
        raise RuntimeError(f"alokasi CUDA gagal di {len(blocks) * 0.5:.1f} GiB (< {gib} GiB). "
                           "Cek RAM Windows: tutup Docker Desktop dan aplikasi berat (Available >= 3 GB).") from e
    finally:
        del blocks
        torch.cuda.empty_cache()


def weights_path() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(MODEL_ID, WEIGHTS_FILE, revision=REVISION, local_files_only=True))


def verify_model() -> dict:
    """Hash bobot dan versi pustaka; dipakai untuk manifest dan pengaman uji."""
    import torch
    import transformers

    p = weights_path()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError("hash bobot model tidak cocok")
    return {"model_id": MODEL_ID, "revision": REVISION, "weights_sha256": WEIGHTS_SHA256,
            "torch": torch.__version__, "transformers": transformers.__version__}


# ---------------------------------------------------------------- model

class LLMScorer:
    """Muat model sekali; ``score(prompts)`` -> skor log P(Yes) [n] dalam batch beku.

    Diagnostik terkumpul: jumlah token prompt, porsi argmax di luar {Yes, No}, dan massa peluang
    P(Yes) + P(No) atas seluruh kosakata (per prompt)."""

    def __init__(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
        self.tok.padding_side = "left"
        self.answer_ids = answer_token_ids(self.tok)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=REVISION, dtype=getattr(torch, DTYPE), local_files_only=True).to("cuda").eval()
        self.answer_ids_t = torch.tensor(self.answer_ids, device="cuda")
        self.answer_w = self.model.lm_head.weight[self.answer_ids_t].detach().float()   # [2, d] float32
        self.reset_stats()

    def reset_stats(self):
        self.n_prompt_tokens = 0
        self.argmax_not_answer = 0
        self.answer_mass = []

    def score(self, prompts: list) -> np.ndarray:
        torch = self.torch
        texts = [chat_text(self.tok, p) for p in prompts]
        out = np.empty(len(texts), dtype=np.float64)
        with torch.no_grad():
            for s, e in batches(len(texts)):
                enc = self.tok(texts[s:e], return_tensors="pt", padding=True).to("cuda")
                h = self.model.model(**enc).last_hidden_state[:, -1, :]          # setelah norm akhir
                full = self.model.lm_head(h).float()                              # bf16, untuk diagnostik
                self.n_prompt_tokens += int(enc.attention_mask.sum())
                self.argmax_not_answer += int((~torch.isin(full.argmax(-1), self.answer_ids_t)).sum())
                self.answer_mass += torch.log_softmax(full, -1)[:, self.answer_ids_t].exp().sum(-1).cpu().tolist()
                out[s:e] = yes_scores(answer_logits(h, self.answer_w).cpu().numpy())
        return out

    def check_consistency(self, prompts: list) -> float:
        """Selisih maksimum logit Yes/No float32 vs logit bf16 dari forward model biasa."""
        torch = self.torch
        enc = self.tok([chat_text(self.tok, p) for p in prompts[:BATCH_SIZE]], return_tensors="pt",
                       padding=True).to("cuda")
        with torch.no_grad():
            ref = self.model(**enc, logits_to_keep=1).logits[:, -1, :][:, self.answer_ids_t].float()
            h = self.model.model(**enc).last_hidden_state[:, -1, :]
            return float((answer_logits(h, self.answer_w) - ref).abs().max())


def chat_text(tok, prompt: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def answer_token_ids(tok) -> list:
    """'Yes' dan 'No' harus masing-masing tepat satu token (diverifikasi, bukan diasumsikan)."""
    ids = []
    for w in ANSWERS:
        enc = tok.encode(w, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"jawaban {w!r} bukan satu token")
        ids.append(enc[0])
    if len(set(ids)) != len(ANSWERS):
        raise RuntimeError("token jawaban tidak unik")
    return ids
