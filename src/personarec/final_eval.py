"""Bantuan uji utama (docs/main_test.md, 19 Des 2026).

Modul ini sengaja terpisah dari modul yang di-hash di configs/hybrid_frozen.json, supaya
file beku tidak berubah. Isinya hanya penyusunan kueri uji, metrik dari daftar rekomendasi,
pemisahan baris uji sebelum dan sesudah T, p-value bootstrap, dan rata-rata atas seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from personarec.ac1 import holm
from personarec.evaluation import EvalSet
from personarec.hybrid import Query
from personarec.metrics import METRICS
from personarec.split import RELEVANT_THRESHOLD, Split

TEST_SEGMENT = {"k0": "cold_k0", "k5": "cold_k5", "warm": "warm"}


def test_queries(es: EvalSet, split: Split, segment: str) -> list:
    """Kueri uji untuk semua pengguna eligible versi 'all' (superset versi 'seen'), urut userid.

    Riwayat: K = 0 kosong; K = 5 konteks lima rating pertama; hangat = rating latih (t < T).
    Film yang dikeluarkan = ``es.excluded`` (D18). Target kosong: ranker tidak melihat uji.
    """
    users = es.eligible_users("all")
    if segment == "k0":
        hist = {}
    elif segment == "k5":
        hist = {u: g["movieId"].tolist() for u, g in split.cold_context.groupby("userid", sort=False)}
    elif segment == "warm":
        hist = {u: g["movieId"].tolist() for u, g in split.warm_train.groupby("userid", sort=False)}
    else:
        raise ValueError(segment)
    return [Query(u, list(hist.get(u, [])), es.excluded[u], {}) for u in users]


def check_recs(recs: dict, es: EvalSet, k: int = 10) -> None:
    """Setiap daftar tepat k film unik dan tidak memuat film yang dikeluarkan."""
    for u, r in recs.items():
        if len(r) != k or len(set(r)) != k or set(r) & es.excluded[u]:
            raise AssertionError(f"rekomendasi tidak sah untuk {u}")


def metric_table(recs: dict, tests: dict) -> pd.DataFrame:
    """Nilai semua metrik per pengguna di ``tests`` (urut userid; index = userid)."""
    rows = [{"userid": u, **{n: f(recs[u], tests[u]) for n, f in METRICS.items()}} for u in sorted(tests)]
    return pd.DataFrame(rows).set_index("userid")


def tests_by_part(es: EvalSet, T: int, version: str = "all") -> dict:
    """Sensitivitas PRD: baris uji cold start dipisah t < T ('before') dan t >= T ('after').

    Per bagian, pengguna eligible jika punya minimal satu film relevan di bagian itu; metrik
    dihitung hanya dari baris uji bagian itu. Daftar rekomendasi tidak berubah.
    """
    t = es.test
    if version == "seen":
        t = t[t["movieId"].isin(es.seen_items)]
    elif version != "all":
        raise ValueError(version)
    out = {}
    for part, mask in (("before", t["t"] < T), ("after", t["t"] >= T)):
        p = t[mask]
        ok = set(p.loc[p["rating"] >= RELEVANT_THRESHOLD, "userid"])
        p = p[p["userid"].isin(ok)]
        out[part] = {u: dict(zip(g["movieId"], g["rating"])) for u, g in p.groupby("userid")}
    return out


def mean_over_seeds(tables: list) -> pd.DataFrame:
    """Rata-rata per pengguna atas seed (tabel harus punya index dan kolom sama)."""
    base = tables[0]
    for x in tables[1:]:
        if not (x.index.equals(base.index) and list(x.columns) == list(base.columns)):
            raise AssertionError("tabel seed tidak sejajar")
    return sum(tables) / len(tables)


def bootstrap_p(diff, idx: np.ndarray) -> float:
    """p-value dua sisi dari distribusi bootstrap rata-rata selisih (resample yang sama dengan
    interval persentil): 2 x min(porsi rata-rata <= 0, porsi >= 0), maksimal 1."""
    means = np.asarray(diff, dtype=float)[idx].mean(axis=1)
    return float(min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean())))


def holm_adjust(pvals: dict) -> dict:
    """Holm atas satu keluarga {nama: p}. Urutan nama tidak memengaruhi hasil."""
    names = list(pvals)
    adj = holm([pvals[n] for n in names])
    return {n: float(a) for n, a in zip(names, adj)}


def candidate_recall(frame: pd.DataFrame, tests: dict, sources) -> dict:
    """Porsi film relevan uji yang masuk kandidat, per sumber dan gabungan (AC6)."""
    rel = {u: {m for m, r in t.items() if r >= RELEVANT_THRESHOLD} for u, t in tests.items()}
    rel = {u: s for u, s in rel.items() if s}
    out = {}
    sub = frame[frame["userid"].isin(set(rel))]
    groups = dict(tuple(sub.groupby("userid")))
    for s in tuple(sources) + ("union",):
        hit = tot = 0
        for u, r in rel.items():
            g = groups.get(u)
            inc = set() if g is None else (set(g["movieId"]) if s == "union" else set(g.loc[g[f"in_{s}"] > 0, "movieId"]))
            hit += len(r & inc)
            tot += len(r)
        out[s] = hit / tot if tot else float("nan")
    return out
