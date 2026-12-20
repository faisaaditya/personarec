"""Tes NCF dan protokol replikasi AC4 (data sintetis)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import personarec.data as D
from personarec import ncf as N
from personarec.quiz import placebo_map

ROOT = Path(__file__).resolve().parents[1]


def ratings(n_users=30, n_items=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_users):
        m = rng.choice(n_items, int(rng.integers(5, 30)), replace=False)
        t = np.sort(rng.integers(0, 50, len(m)))
        rows += [(f"u{k:02d}", int(a) * 10, float(rng.integers(1, 11)) / 2, int(b)) for a, b in zip(m, t)]
    return pd.DataFrame(rows, columns=["userid", "movieId", "rating", "t"])


def test_leave_last_out_order_and_disjoint():
    r = ratings()
    d = N.leave_last_out(r, r["userid"].unique())
    for k, u in enumerate(d.users):
        g = r[r["userid"] == u].sort_values(["t", "movieId"], kind="mergesort")
        ids = np.searchsorted(d.items, g["movieId"].to_numpy())
        assert d.test_item[k] == ids[-1] and d.val_item[k] == ids[-2]
        full = set(d.train_full[d.train_full[:, 0] == k, 1])
        val = set(d.train_val[d.train_val[:, 0] == k, 1])
        assert d.test_item[k] not in full and full == set(ids[:-1])
        assert d.val_item[k] not in val and val == set(ids[:-2])
        assert d.rated[k] == set(ids)


def test_tie_on_time_broken_by_movie_id():
    r = pd.DataFrame({"userid": ["a"] * 4, "movieId": [30, 10, 20, 40], "rating": 4.0, "t": [1, 5, 5, 2]})
    d = N.leave_last_out(r, ["a"])
    assert d.items[d.test_item[0]] == 20 and d.items[d.val_item[0]] == 10


def test_eval_negatives_valid_and_deterministic():
    r = ratings()
    d = N.leave_last_out(r, r["userid"].unique())
    a = N.eval_negatives(d.rated, len(d.items), 42, n=50)
    b = N.eval_negatives(d.rated, len(d.items), 42, n=50)
    c = N.eval_negatives(d.rated, len(d.items), 43, n=50)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    for k in range(len(d.users)):
        assert len(set(a[k])) == 50 and not set(a[k]) & d.rated[k]


def test_train_negatives_avoid_train_positives():
    r = ratings()
    d = N.leave_last_out(r, r["userid"].unique())
    neg = N.train_negatives(d.train_full, len(d.items), np.random.default_rng(0))
    assert len(neg) == 4 * len(d.train_full)
    keys = set(map(tuple, d.train_full.tolist()))
    assert not any(tuple(x) in keys for x in neg.tolist())


def test_rank_ties_count_against_positive_and_metrics():
    rank = N.rank_of_positive(np.array([1.0, 1.0, 5.0]), np.array([[1.0, 0.0], [2.0, 3.0], [0.0, 0.0]]))
    assert rank.tolist() == [1, 2, 0]
    m = N.metrics_from_rank(np.array([0, 2, 9, 10]))
    assert m["HR@3"].tolist() == [1, 1, 0, 0] and m["HR@10"].tolist() == [1, 1, 1, 0]
    assert m.loc[0, "NDCG@10"] == 1.0 and m.loc[1, "NDCG@3"] == pytest.approx(0.5)


def test_select_epoch_mean_and_tie():
    assert N.select_epoch([[0.1, 0.3, 0.2], [0.1, 0.1, 0.4]]) == 3
    assert N.select_epoch([[0.2, 0.2], [0.2, 0.2]]) == 1


def test_model_modes_and_placebo_changes_input():
    import torch

    tr = np.random.default_rng(0).uniform(1, 7, (6, 5)).astype(np.float32)
    m = N.build_model(6, 10, tr)
    none = N.build_model(6, 10, None)
    assert hasattr(m, "trait_vecs") and not hasattr(none, "trait_vecs")
    assert m.mlp[0].in_features == 2 * N.EMB_DIM + N.TRAIT_DIM and none.mlp[0].in_features == 2 * N.EMB_DIM
    pmap = {f"u{k}": tr[k] for k in range(6)}
    pl = N.trait_matrix(sorted(pmap), placebo_map(pmap, 42))
    assert sorted(map(tuple, pl.tolist())) == sorted(map(tuple, tr.tolist())) and not np.array_equal(pl, tr)
    u = torch.arange(6)
    i = torch.zeros(6, dtype=torch.long)
    torch.manual_seed(0)
    a = N.build_model(6, 10, tr)
    torch.manual_seed(0)
    b = N.build_model(6, 10, pl)
    with torch.no_grad():
        a.trait_vecs.normal_(0, 1)
        b.trait_vecs.copy_(a.trait_vecs)
        assert not torch.allclose(a(u, i), b(u, i))


def test_train_cpu_deterministic_and_learns():
    r = ratings(n_users=20, n_items=60)
    d = N.leave_last_out(r, r["userid"].unique())
    tr = np.random.default_rng(1).uniform(1, 7, (len(d.users), 5)).astype(np.float32)
    curve = []
    m1 = N.train(d.train_full, len(d.users), len(d.items), tr, 7, 2, "cpu",
                 on_epoch=lambda ep, mdl: curve.append(ep))
    m2 = N.train(d.train_full, len(d.users), len(d.items), tr, 7, 2, "cpu")
    assert curve == [1, 2]
    assert all(np.array_equal(p.detach().numpy(), q.detach().numpy()) for p, q in zip(m1.parameters(), m2.parameters()))
    neg = N.eval_negatives(d.rated, len(d.items), 42, n=20)
    res = N.evaluate(m1, d.test_item, neg, "cpu")
    assert len(res) == len(d.users) and set(res.columns) == {f"{a}@{k}" for a in ("HR", "NDCG") for k in N.KS}


def test_cuda_graph_matches_eager():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("tanpa CUDA")
    rng = np.random.default_rng(0)
    pairs = np.unique(np.column_stack([rng.integers(0, 50, 3000), rng.integers(0, 300, 3000)]), axis=0)
    tr = rng.uniform(1, 7, (50, 5)).astype(np.float32)
    a = N.train(pairs, 50, 300, tr, 3, 2, "cuda", use_graph=True)
    b = N.train(pairs, 50, 300, tr, 3, 2, "cuda", use_graph=False)
    assert max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters())) < 1e-4


def _script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_ac4", ROOT / "scripts" / "run_ac4.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr, name in (("OUT", "res.json"), ("STARTED", "started"), ("MANIFEST", "tidak_ada.json")):
        monkeypatch.setattr(mod, attr, tmp_path / name)

    def touched(*a, **k):
        raise AssertionError("data dibaca sebelum guard")
    monkeypatch.setattr(D, "load_ratings_dedup", touched)
    monkeypatch.setattr(D, "load_personality", touched)
    return mod


def test_ac4_script_guard_and_rerun(tmp_path, monkeypatch):
    mod = _script(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="file beku"):
        mod.main()
    assert not (tmp_path / "started").exists()
    (tmp_path / "started").write_text("x")
    assert mod.main() == 1


def test_direction_rule(tmp_path, monkeypatch):
    mod = _script(tmp_path, monkeypatch)
    assert mod.direction({"mean": 0.01, "ci_low": 0.001})["verdict"] == "didukung"
    assert mod.direction({"mean": 0.01, "ci_low": -0.001})["verdict"] == "arah sama, tidak didukung"
    assert mod.direction({"mean": 0.0, "ci_low": -0.01})["verdict"] == "arah berbeda"
