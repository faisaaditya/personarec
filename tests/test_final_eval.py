"""Tes bantuan uji utama dan pengaman skrip uji (data sintetis; data uji asli tidak disentuh)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import personarec.data as D
from personarec import final_eval as F
from personarec import metrics as M
from personarec import split as S
from personarec.evaluation import build_eval_sets, user_test_dict
from test_split import make_ratings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def setup():
    raw = make_ratings(n_users=60)
    sp = S.build_split(raw)
    ded = D.dedup_ratings(raw)
    sp = S.apply_split(ded, sp.cold_users, sp.warm_users, sp.T)
    return sp, build_eval_sets(sp, ded)


def test_queries_history_exclusion_and_no_targets(setup):
    sp, sets = setup
    for seg in ("k0", "k5", "warm"):
        es = sets[F.TEST_SEGMENT[seg]]
        qs = F.test_queries(es, sp, seg)
        assert [q.userid for q in qs] == es.eligible_users("all")
        for q in qs:
            assert q.targets == {} and q.excluded == es.excluded[q.userid]
            assert not set(q.history) & set(es.test.loc[es.test["userid"] == q.userid, "movieId"])
            if seg == "k0":
                assert q.history == []
            elif seg == "k5":
                assert q.history == sp.cold_context.loc[sp.cold_context["userid"] == q.userid, "movieId"].tolist()
            else:
                g = sp.warm_train[sp.warm_train["userid"] == q.userid]
                assert q.history == g["movieId"].tolist() and (g["t"] < sp.T).all()


def test_parts_split_rows_by_T(setup):
    sp, sets = setup
    es = sets["cold_k0"]
    parts = F.tests_by_part(es, sp.T)
    full = user_test_dict(es, "all")
    t = es.test.set_index(["userid", "movieId"])["t"]
    for part, tests in parts.items():
        for u, d in tests.items():
            assert any(r >= 4 for r in d.values())
            for m in d:
                assert (t[(u, m)] < sp.T) == (part == "before")
                assert full[u][m] == d[m]
    # setiap baris uji relevan dari pengguna eligible jatuh tepat di satu bagian
    for u, d in full.items():
        for m, r in d.items():
            if r >= 4:
                assert sum(m in parts[p].get(u, {}) for p in parts) == 1


def test_bootstrap_p_matches_interval():
    idx = M.bootstrap_indices(200)
    rng = np.random.default_rng(0)
    pos = rng.normal(1.0, 0.1, 200)
    assert F.bootstrap_p(pos, idx) == 0.0
    noise = rng.normal(0.0, 1.0, 200)
    p = F.bootstrap_p(noise, idx)
    ci = M.bootstrap_ci(noise, idx)
    assert 0 < p <= 1 and (ci["ci_low"] < 0 < ci["ci_high"]) == (p >= 0.05)
    assert F.bootstrap_p(np.zeros(200), idx) == 1.0


def test_holm_adjust_order_invariant():
    p = {"a": 0.01, "b": 0.04, "c": 0.03}
    a = F.holm_adjust(p)
    b = F.holm_adjust(dict(reversed(list(p.items()))))
    assert a == b and a["a"] == pytest.approx(0.03) and a["c"] == pytest.approx(0.06) and a["b"] == pytest.approx(0.06)


def test_mean_over_seeds_and_alignment():
    t1 = pd.DataFrame({"x": [1.0, 2.0]}, index=["u1", "u2"])
    t2 = pd.DataFrame({"x": [3.0, 4.0]}, index=["u1", "u2"])
    assert F.mean_over_seeds([t1, t2])["x"].tolist() == [2.0, 3.0]
    with pytest.raises(AssertionError):
        F.mean_over_seeds([t1, t2.iloc[::-1]])


def test_check_recs_rejects_invalid(setup):
    _, sets = setup
    es = sets["cold_k0"]
    u = es.eligible_users("all")[0]
    free = [m for m in range(10_000, 10_020)]
    F.check_recs({u: free[:10]}, es)
    for bad in (free[:9], free[:9] + [free[0]], free[:9] + [next(iter(es.excluded[u]))]):
        with pytest.raises(AssertionError):
            F.check_recs({u: bad}, es)


def test_metric_table_and_candidate_recall():
    tests = {"u1": {1: 5.0, 2: 3.0}, "u2": {3: 4.0, 4: 4.5}}
    tb = F.metric_table({"u1": [1, 9], "u2": [9, 8]}, tests)
    assert tb.index.tolist() == ["u1", "u2"] and tb.loc["u1", "HR@10"] == 1.0 and tb.loc["u2", "HR@10"] == 0.0
    frame = pd.DataFrame({"userid": ["u1", "u1", "u2"], "movieId": [1, 2, 3],
                          "in_popularity": [1.0, 0.0, 0.0], "in_quiz": [0.0, 1.0, 1.0]})
    r = F.candidate_recall(frame, tests, ("popularity", "quiz"))
    assert r == {"popularity": 1 / 3, "quiz": 1 / 3, "union": 2 / 3}


def _script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_main_test", ROOT / "scripts" / "run_main_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path / "results.json")
    monkeypatch.setattr(mod, "STARTED", tmp_path / "started")
    monkeypatch.setattr(mod, "MANIFEST", tmp_path / "tidak_ada.json")

    def touched(*a, **k):
        raise AssertionError("data dibaca sebelum guard")
    monkeypatch.setattr(D, "load_ratings_dedup", touched)
    monkeypatch.setattr(D, "load_personality", touched)
    return mod


def test_script_refuses_without_frozen_file_before_reading_data(tmp_path, monkeypatch):
    mod = _script(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="file beku"):
        mod.main()
    assert not (tmp_path / "started").exists()


def test_script_refuses_rerun(tmp_path, monkeypatch):
    mod = _script(tmp_path, monkeypatch)
    (tmp_path / "started").write_text("x")
    assert mod.main() == 1
    (tmp_path / "started").unlink()
    (tmp_path / "results.json").write_text("{}")
    assert mod.main() == 1
