"""Tes pembulatan kuis ke tingkat dan pengaman skrip AC10 (data sintetis)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import personarec.data as D
from personarec import quiz_levels as QL

ROOT = Path(__file__).resolve().parents[1]


def tipi(n=300, seed=0):
    """Skor sintetis gaya TIPI: 1-7, langkah 0,5 (banyak nilai sama di batas)."""
    return np.random.default_rng(seed).integers(2, 15, size=(n, 5)) / 2


def test_cuts_are_training_quantiles_and_ties_go_down():
    X = tipi()
    lv = QL.fit_levels(X, 3)
    assert np.allclose(lv.cuts, np.quantile(X, [1 / 3, 2 / 3], axis=0).T)
    for j in range(5):
        q1, q2 = lv.cuts[j]
        for x, want in ((q1, 0), (q1 + 1e-9, 1), (q2, 1), (q2 + 1e-9, 2), (1.0, 0), (7.0, 2)):
            v = np.full(5, 4.0)
            v[j] = x
            assert lv.level(v)[j] == want


def test_values_are_level_medians_and_sizes_sum():
    X = tipi()
    lv = QL.fit_levels(X, 3)
    for j in range(5):
        lab = np.array([lv.level(r)[j] for r in X])
        assert lv.sizes[j].sum() == len(X)
        for k in range(3):
            assert lv.values[j, k] == np.median(X[lab == k, j])
            assert lv.sizes[j, k] == (lab == k).sum()


def test_five_levels_and_monotone_values():
    X = tipi(seed=1)
    lv = QL.fit_levels(X, 5)
    assert lv.cuts.shape == (5, 4) and lv.values.shape == (5, 5)
    for j in range(5):
        v = lv.values[j][~np.isnan(lv.values[j])]
        assert np.all(np.diff(v) > 0)


def test_rounded_map_touches_only_given_users():
    X = tipi(n=50)
    pmap = {f"u{i}": X[i] for i in range(50)}
    lv = QL.fit_levels(X[10:], 3)
    u0 = pmap["u0"]
    out = QL.rounded_map(pmap, ["u0", "u1"], lv)
    assert all(out[u] is pmap[u] for u in pmap if u not in ("u0", "u1"))
    for u in ("u0", "u1"):
        assert np.array_equal(out[u], lv.round(pmap[u]))
        assert set(out[u][j] for j in range(5)) <= set(lv.values.ravel())
    assert pmap["u0"] is u0                            # peta asli tidak diubah


def test_empty_level_is_rejected_when_used():
    X = np.column_stack([np.r_[np.full(10, 1.0), np.full(10, 7.0)]] * 5)
    lv = QL.fit_levels(X, 3)                           # batas 1,0 dan 7,0: tingkat tinggi kosong
    assert lv.sizes[0].tolist() == [10, 10, 0] and np.isnan(lv.values[0, 2])
    assert lv.round(np.full(5, 7.0)).tolist() == [7.0] * 5
    with pytest.raises(AssertionError):
        lv.round(np.full(5, 7.5))


def test_bad_input():
    with pytest.raises(ValueError):
        QL.fit_levels(np.ones((5, 4)), 3)


def _script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_ac10", ROOT / "scripts" / "run_ac10.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr, name in (("OUT", "res.json"), ("STARTED", "started"), ("MANIFEST", "tidak_ada.json")):
        monkeypatch.setattr(mod, attr, tmp_path / name)

    def touched(*a, **k):
        raise AssertionError("data dibaca sebelum guard")
    monkeypatch.setattr(D, "load_ratings_dedup", touched)
    monkeypatch.setattr(D, "load_personality", touched)
    return mod


def test_ac10_script_guard_before_data(tmp_path, monkeypatch):
    mod = _script(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="file beku"):
        mod.main()
    assert not (tmp_path / "started").exists()


def test_ac10_script_refuses_rerun(tmp_path, monkeypatch):
    mod = _script(tmp_path, monkeypatch)
    (tmp_path / "started").write_text("x")
    assert mod.main() == 1


def test_decision_rule():
    spec = importlib.util.spec_from_file_location("run_ac10", ROOT / "scripts" / "run_ac10.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.decide({"mean": 0.004, "ci_low": 0.001}, 0.03)["large_loss"] is True
    assert mod.decide({"mean": 0.004, "ci_low": -0.001}, 0.03)["large_loss"] is False   # interval memuat 0
    assert mod.decide({"mean": 0.002, "ci_low": 0.001}, 0.03)["large_loss"] is False    # < 10%
    assert mod.decide({"mean": 0.003, "ci_low": 0.001}, 0.03)["large_loss"] is True     # tepat 10%
