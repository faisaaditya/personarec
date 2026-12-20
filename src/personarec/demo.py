"""Demo statis: skoring TIPI, 243 profil, dan susunan file demo (keputusan 20 Des 2026, docs/demo.md).

Semua logika kuis ada di sini dan dites. Halaman (demo/index.html) hanya mencari tingkat di tabel
``level_table`` dan daftar film per kunci profil; halaman tidak menghitung skor sendiri.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from personarec.quiz import TRAITS
from personarec.quiz_levels import Levels

# TIPI (Gosling, Rentfrow dan Swann 2003): "I see myself as: ...", skala 1-7.
# (nomor butir, teks, sifat, dibalik). Butir dibalik dihitung 8 - x; skor sifat = rata-rata dua butir.
TIPI_ITEMS = (
    (1, "Extraverted, enthusiastic.", "extraversion", False),
    (2, "Critical, quarrelsome.", "agreeableness", True),
    (3, "Dependable, self-disciplined.", "conscientiousness", False),
    (4, "Anxious, easily upset.", "emotional_stability", True),
    (5, "Open to new experiences, complex.", "openness", False),
    (6, "Reserved, quiet.", "extraversion", True),
    (7, "Sympathetic, warm.", "agreeableness", False),
    (8, "Disorganized, careless.", "conscientiousness", True),
    (9, "Calm, emotionally stable.", "emotional_stability", False),
    (10, "Conventional, uncreative.", "openness", True),
)
SCALE = (
    "Disagree strongly", "Disagree moderately", "Disagree a little", "Neither agree nor disagree",
    "Agree a little", "Agree moderately", "Agree strongly",
)
LEVEL_NAMES = ("low", "middle", "high")
MIDDLE = 1
N_LEVELS = 3


def trait_items(trait: str) -> tuple:
    """(butir biasa, butir dibalik) untuk satu sifat, sebagai nomor butir."""
    items = [it for it in TIPI_ITEMS if it[2] == trait]
    plain = [n for n, _, _, rev in items if not rev]
    rev = [n for n, _, _, r in items if r]
    if len(plain) != 1 or len(rev) != 1:
        raise AssertionError(f"pemetaan TIPI salah untuk {trait}")
    return plain[0], rev[0]


def _check_answer(x) -> None:
    if x is not None and (not isinstance(x, (int, np.integer)) or not 1 <= x <= 7):
        raise ValueError(f"jawaban harus bilangan bulat 1-7 atau kosong, bukan {x!r}")


def trait_score(plain, reverse) -> float | None:
    """Skor satu sifat dari jawaban butir biasa dan butir dibalik (1-7). Kosong (None) jika salah satu kosong."""
    _check_answer(plain)
    _check_answer(reverse)
    if plain is None or reverse is None:
        return None
    return (plain + (8 - reverse)) / 2


def tipi_scores(answers: dict) -> dict:
    """``answers``: nomor butir (1-10) -> 1-7 atau None. Mengembalikan sifat -> skor atau None."""
    unknown = set(answers) - {n for n, *_ in TIPI_ITEMS}
    if unknown:
        raise ValueError(f"nomor butir tidak dikenal: {sorted(unknown)}")
    out = {}
    for t in TRAITS:
        p, r = trait_items(t)
        out[t] = trait_score(answers.get(p), answers.get(r))
    return out


def trait_level(levels: Levels, trait: str, score) -> int:
    """Tingkat satu sifat. Sifat kosong -> tingkat tengah (PRD, Edge cases: kuis setengah diisi)."""
    if score is None:
        return MIDDLE
    j = TRAITS.index(trait)
    return int(np.searchsorted(levels.cuts[j], float(score), side="left"))


def profile_key(level_tuple) -> str:
    """Kunci profil: satu digit tingkat (0/1/2) per sifat, urut ``TRAITS``."""
    lv = tuple(int(x) for x in level_tuple)
    if len(lv) != len(TRAITS) or any(x not in range(N_LEVELS) for x in lv):
        raise ValueError(f"tingkat tidak sah: {level_tuple!r}")
    return "".join(str(x) for x in lv)


def profile_from_answers(levels: Levels, answers: dict) -> str:
    sc = tipi_scores(answers)
    return profile_key(trait_level(levels, t, sc[t]) for t in TRAITS)


def all_profiles(levels: Levels) -> dict:
    """Kunci profil -> vektor 5 sifat (nilai yang mewakili tiap tingkat = median pengguna latih, D12)."""
    if levels.n_levels != N_LEVELS:
        raise ValueError("demo memakai 3 tingkat (D12, AC10)")
    if np.isnan(levels.values).any():
        raise AssertionError("ada tingkat kosong")
    rows = np.arange(len(TRAITS))
    return {profile_key(lv): levels.values[rows, list(lv)].astype(np.float64)
            for lv in product(range(N_LEVELS), repeat=len(TRAITS))}


def level_table(levels: Levels) -> dict:
    """Sifat -> tabel 8 x 8 [jawaban butir biasa][jawaban butir dibalik] -> tingkat; indeks 0 = kosong.

    Halaman memakai tabel ini apa adanya, jadi aturan skoring hanya ada di Python.
    """
    table = {}
    for t in TRAITS:
        rows = []
        for p in range(8):
            rows.append([trait_level(levels, t, trait_score(p or None, r or None)) for r in range(8)])
        table[t] = rows
    return table


def check_list(ids, k: int = 10) -> None:
    ids = list(ids)
    if len(ids) != k or len(set(ids)) != k:
        raise AssertionError(f"daftar harus berisi {k} film unik")


def demo_payload(levels: Levels, hybrid: dict, popularity: list, movies: dict, meta: dict) -> dict:
    """Isi ``profiles.json``. ``hybrid``: kunci profil -> 10 movieId; ``movies``: movieId -> (judul, genre)."""
    keys = set(all_profiles(levels))
    if set(hybrid) != keys:
        raise AssertionError("daftar hybrid harus ada untuk tepat 243 profil")
    for ids in hybrid.values():
        check_list(ids)
    check_list(popularity)
    used = {m for ids in hybrid.values() for m in ids} | set(popularity)
    missing = used - set(movies)
    if missing:
        raise AssertionError(f"{len(missing)} film tanpa metadata")
    return {
        "meta": meta,
        "traits": list(TRAITS),
        "level_names": list(LEVEL_NAMES),
        "items": [{"n": n, "text": txt, "trait": t, "reverse": rev} for n, txt, t, rev in TIPI_ITEMS],
        "scale": list(SCALE),
        "items_by_trait": {t: list(trait_items(t)) for t in TRAITS},
        "level_table": level_table(levels),
        "levels": levels.summary(),
        "popularity": [int(m) for m in popularity],
        "hybrid": {k: [int(m) for m in hybrid[k]] for k in sorted(hybrid)},
        "movies": {str(m): {"title": movies[m][0], "genres": movies[m][1]} for m in sorted(used)},
    }
