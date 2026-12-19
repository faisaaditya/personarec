"""Tes teks film D13 dan fungsi embedding (data sintetis, tanpa memuat model)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from personarec import content as C

T = 1000


def movies():
    return pd.DataFrame({"movieId": [1, 2, 3, 4, 5],
                         "genres": ["Action|Comedy", "(no genres listed)", "(no genres listed)", "Drama", "Horror"]})


def tags():
    return pd.DataFrame({
        "userId":   [10, 11, 12, 10, 10, 13, 14, 15, 10],
        "movieId":  [1,  1,  1,  1,  1,  2,  3,  4,  5],
        "tag":      [" Funny", "funny", "B-tag", "a-tag", "funny", "cult", "late", "x", "y"],
        "timestamp": [5,  6,  7,  8,  9,  10, T,  T - 1, 2000],
    })


def test_tags_before_T_only_lowercased_counted_per_user():
    tt = C.top_tags(tags(), T)
    # film 1: 'funny' dari pengguna 10 dan 11 (pengguna 10 dua kali dihitung sekali) -> 2; a-tag, b-tag -> 1
    assert tt[1] == ["funny", "a-tag", "b-tag"]
    assert 3 not in tt.index            # timestamp == T tidak dipakai
    assert 5 not in tt.index            # timestamp > T
    assert tt[4] == ["x"]


def test_top_tags_cut_at_max():
    t = pd.DataFrame({"userId": range(30), "movieId": 1, "tag": [f"t{i:02d}" for i in range(30)], "timestamp": 1})
    assert C.top_tags(t, T, max_tags=20)[1] == [f"t{i:02d}" for i in range(20)]


def test_movie_texts_rules():
    df = C.movie_texts(movies(), tags(), T, catalog=[1, 2, 3, 4, 5, 99]).set_index("movieId")
    assert df.loc[1, "text"] == "Genres: Action, Comedy. Tags: funny, a-tag, b-tag."
    assert df.loc[2, "text"] == "Tags: cult."                 # hanya tag
    assert 3 not in df.index                                   # tanpa genre, tag tidak < T
    assert df.loc[5, "text"] == "Genres: Horror."             # tag sesudah T dibuang
    assert 99 not in df.index                                  # tidak ada di 32M (D14)
    assert list(df.index) == sorted(df.index)
    assert df.loc[2, "has_genre"] == False and df.loc[1, "n_tags"] == 3  # noqa: E712


def test_movie_texts_respects_catalog():
    df = C.movie_texts(movies(), tags(), T, catalog=[1])
    assert df["movieId"].tolist() == [1]


def test_mean_pool_uses_mask():
    torch = pytest.importorskip("torch")
    h = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert C.mean_pool(h, mask).tolist() == [[2.0, 3.0]]


def test_nearest_exact_with_tiebreak():
    e = np.array([[1, 0], [1, 0], [0.6, 0.8], [1, 0], [0, 1]], dtype=np.float32)
    ids = np.array([50, 40, 30, 20, 10])
    nn = C.nearest(e, ids, query=50, k=3)
    assert nn["movieId"].tolist() == [20, 40, 30]    # seri (sim 1) -> movieId menaik
    assert 50 not in nn["movieId"].tolist()


def test_identical_texts_get_identical_vectors():
    calls = []

    def fake(texts, **kw):
        calls.append(list(texts))
        rng = np.random.default_rng(len(calls))
        # vektor bergantung posisi batch: teks sama di posisi berbeda akan berbeda kalau di-embed dua kali
        e = np.array([[len(t), i * 1e-8 + rng.random() * 1e-8] for i, t in enumerate(texts)], dtype=np.float32)
        return e, {"device": "fake"}

    texts = ["Genres: Drama.", "Genres: Comedy.", "Genres: Drama.", "Tags: x.", "Genres: Drama."]
    emb, info = C.embed_unique(texts, embed_fn=fake, device="cpu")
    assert calls == [["Genres: Drama.", "Genres: Comedy.", "Tags: x."]]       # sekali per teks unik
    assert info["n_texts"] == 5 and info["n_unique_texts"] == 3
    assert emb.shape == (5, 2)
    assert np.array_equal(emb[0], emb[2]) and np.array_equal(emb[0], emb[4])
    assert not np.array_equal(emb[0], emb[1])
