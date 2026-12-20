"""Tes SASRec (implementasi ulang) dan pengaman skrip AC3 (data sintetis)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import personarec.data as D
from personarec import sasrec as S

ROOT = Path(__file__).resolve().parents[1]


def fit_df(n_users=12, n_items=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_users):
        m = rng.choice(n_items, int(rng.integers(3, 15)), replace=False) * 10
        t = np.sort(rng.integers(0, 100, len(m)))
        rows += [(f"u{k:02d}", int(a), 4.0, int(b)) for a, b in zip(m, t)]
    return pd.DataFrame(rows, columns=["userid", "movieId", "rating", "t"])


def test_vocab_and_padding():
    v = S.Vocab([30, 10, 20, 10])
    assert v.encode([10, 20, 30, 99]).tolist() == [1, 2, 3, 0]
    assert S.left_pad([5, 6], 4).tolist() == [0, 0, 5, 6]
    assert S.left_pad(list(range(1, 8)), 4).tolist() == [4, 5, 6, 7]


def test_sequences_order_and_shift():
    df = pd.DataFrame({"userid": ["a"] * 4 + ["b"], "movieId": [30, 10, 20, 40, 10], "rating": 4.0, "t": [1, 5, 5, 2, 0]})
    seqs = S.sequences(df)
    assert seqs["a"] == [30, 40, 10, 20]
    v = S.Vocab(df["movieId"])
    inp, pos, owned = S.training_arrays(seqs, v)
    assert len(inp) == 1                                     # pengguna b (1 film) tidak dilatih
    enc = v.encode([30, 40, 10, 20])
    assert inp[0][-3:].tolist() == enc[:-1].tolist() and pos[0][-3:].tolist() == enc[1:].tolist()
    assert (inp[0][:-3] == 0).all()


def test_negatives_outside_user_items_and_padding():
    df = fit_df()
    v = S.Vocab(df["movieId"])
    inp, pos, owned = S.training_arrays(S.sequences(df), v)
    neg = S.sample_negatives(pos, owned, len(v), np.random.default_rng(0))
    for r in range(len(pos)):
        assert ((neg[r] > 0) == (pos[r] > 0)).all()
        assert not set(neg[r][neg[r] > 0]) & set(owned[r])


def test_causal_mask_no_future_leak():
    torch.manual_seed(0)
    m = S.build_model(20).eval()
    a = torch.as_tensor(S.left_pad([1, 2, 3, 4, 5])).unsqueeze(0)
    b = torch.as_tensor(S.left_pad([1, 2, 3, 9, 7])).unsqueeze(0)
    with torch.no_grad():
        ha, hb = m.encode(a), m.encode(b)
    assert torch.allclose(ha[0, :-2], hb[0, :-2], atol=1e-6)
    assert not torch.allclose(ha[0, -1], hb[0, -1])


def test_recommend_excludes_and_breaks_ties_by_movie_id():
    v = S.Vocab([10, 20, 30, 40, 50])

    class Flat(torch.nn.Module):
        def eval(self):
            return self

        def last_scores(self, seq):
            return torch.tensor([[1.0, 2.0, 2.0, 0.5, 2.0]]).repeat(len(seq), 1)

    out = S.recommend_all(Flat(), {"u": [10]}, {"u": frozenset({30})}, v, "cpu", k=3)
    assert out["u"] == [20, 50, 10]


def test_early_stop():
    es = S.EarlyStop(patience=2)
    stops = [es.update(ep, v) for ep, v in enumerate([0.1, 0.3, 0.3, 0.2, 0.25], start=1)]
    assert es.best_epoch == 2 and stops == [False, False, False, True, True]


def test_fit_cpu_deterministic():
    df = fit_df()
    seen = []
    m1, v1 = S.fit(df, 5, 2, "cpu", on_epoch=lambda ep, m, v: seen.append(ep) or False)
    m2, _ = S.fit(df, 5, 2, "cpu")
    assert seen == [1, 2]
    assert all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters()))
    hist = S.sequences(df)
    recs = S.recommend_all(m1, hist, {u: frozenset(h) for u, h in hist.items()}, v1, "cpu")
    assert all(len(r) == 10 and not set(r) & set(hist[u]) for u, r in recs.items())


def _script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_ac3", ROOT / "scripts" / "run_ac3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr, name in (("OUT", "res.json"), ("STARTED", "started"), ("MANIFEST", "tidak_ada.json")):
        monkeypatch.setattr(mod, attr, tmp_path / name)

    def touched(*a, **k):
        raise AssertionError("data dibaca sebelum guard")
    monkeypatch.setattr(D, "load_ratings_dedup", touched)
    monkeypatch.setattr(D, "load_personality", touched)
    return mod


def test_ac3_script_guard_rerun_and_rule(tmp_path, monkeypatch):
    mod = _script(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="file beku"):
        mod.main()
    assert not (tmp_path / "started").exists()
    (tmp_path / "started").write_text("x")
    assert mod.main() == 1
    assert mod.verdict({"ci_low": 0.001, "p_holm": 0.01}) == "hybrid lebih baik"
    assert mod.verdict({"ci_low": 0.001, "p_holm": 0.08}) == "tidak terbukti lebih baik"
    assert mod.verdict({"ci_low": -0.001, "p_holm": 0.01}) == "tidak terbukti lebih baik"
