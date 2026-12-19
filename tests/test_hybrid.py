"""Tes hybrid (data sintetis)."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from personarec import hybrid as H
from personarec.evaluation import training_ratings, validation_split
from personarec.quiz import TRAITS, placebo_map
from personarec.split import apply_split, compute_T, eligible_users
from test_split import make_ratings


def setup(n_users=60):
    r = make_ratings(n_users=n_users)
    users = eligible_users(r)
    T = compute_T(r[r["userid"].isin(set(users[8:]))], 0.8)
    sp = apply_split(r, users[:8], users[8:], T)
    tr = training_ratings(sp)
    t_val = validation_split(sp)[0].T
    return r, users, sp, tr, t_val


def test_partition_and_folds():
    _, _, _, tr, _ = setup()
    R, V = H.partition_users(tr)
    assert not set(R) & set(V) and set(R) | set(V) == set(tr["userid"])
    f1, f2 = H.folds(R, 42), H.folds(R, 42)
    assert f1 == f2 and sorted(sum(f1, [])) == sorted(R) and H.folds(R, 43) != f1


def test_queries_targets_context_and_exclusion():
    _, _, _, tr, t_val = setup()
    u = tr["userid"].value_counts().index[0]
    g = tr[tr["userid"] == u]
    q0 = H.cold_queries(tr, [u], "k0")[0]
    q5 = H.cold_queries(tr, [u], "k5")[0]
    assert list(q0.targets) == g["movieId"].tail(5).tolist() and q0.history == []
    assert q5.history == g["movieId"].head(5).tolist()
    assert q0.excluded == frozenset(g["movieId"]) - frozenset(q0.targets)
    qw = H.warm_queries(tr, [u], t_val)
    if qw:
        assert all(m in set(g.loc[g["t"] < t_val, "movieId"]) for m in qw[0].history)
        assert set(qw[0].targets) <= set(g.loc[g["t"] >= t_val, "movieId"])


def test_plan_fits_has_no_leakage():
    _, users, sp, tr, t_val = setup()
    R, V = H.partition_users(tr)
    assert (tr["t"] < sp.T).all() and not set(tr["userid"]) & set(users[:8])
    for stage in ("train", "valid", "final"):
        for name, pool, qs in H.plan_fits(tr, R, V, 42, t_val, stage):
            qusers = {q.userid for ql in qs.values() for q in ql}
            if stage == "train":
                assert not set(pool["userid"]) & set(V)            # V tidak pernah masuk fit grup latih
            if name.startswith("cold"):
                assert not set(pool["userid"]) & qusers             # pseudo-cold tidak ada di data fit
            else:
                assert (pool["t"] < t_val).all()
            for ql in qs.values():
                for q in ql:
                    assert not set(q.targets) & q.excluded


def gens_for(tr, users, seed=7):
    pmap = dict(zip(users, np.random.default_rng(0).normal(4, 1, size=(len(users), 5))))
    items = np.array(sorted(tr["movieId"].unique()))
    emb = np.random.default_rng(1).normal(size=(len(items), 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    movies = pd.DataFrame({"movieId": items, "title": [f"Film ({1990 + i % 30})" for i in range(len(items))],
                           "genres": np.where(items % 2 == 0, "Drama", "Comedy|Horror")})
    pmaps = {"personality": pmap, "placebo": placebo_map(pmap, seed)}
    return H.Generators(emb, items, movies), pmaps, set(tr["movieId"])


def test_groups_labels_modes_and_placebo():
    _, users, _, tr, t_val = setup()
    R, V = H.partition_users(tr)
    gens, pmaps, cat = gens_for(tr, users)
    pool = tr[tr["userid"].isin(set(R))]
    gens.fit(pool, cat, pmaps)
    qs = H.cold_queries(tr, V, "k5")
    out = H.build_groups(gens, qs, "k5", H.MODES)
    p, pl, no = out["personality"], out["placebo"], out["none"]
    # label = rating x 2 untuk target di kandidat, 0 untuk lainnya
    for q in qs:
        f = p[p["userid"] == q.userid]
        for m, lab in zip(f["movieId"], f["label"]):
            assert lab == int(round(q.targets.get(m, 0) * 2))
    # mode tanpa kepribadian: tanpa fitur sifat, tanpa kolom kuis, tanpa film yang hanya dari kuis
    assert not [c for c in no.columns if c.startswith("trait_") or c.endswith("_quiz")]
    assert not [c for c in H.features("k5", "none") if c.startswith("trait_") or c.endswith("_quiz")]
    assert (no[["in_popularity", "in_itemknn", "in_content"]].sum(axis=1) > 0).all()
    assert "quiz" not in H.segment_sources("k0", "none")
    # placebo: sifat dan model kuis memakai peta placebo
    u = qs[0].userid
    zpl = (pmaps["placebo"][u] - gens.quiz["placebo"].mean_) / gens.quiz["placebo"].std_
    assert np.allclose(pl.loc[pl["userid"] == u, [f"trait_{t}" for t in TRAITS]].iloc[0].to_numpy(), zpl)
    assert np.array_equal(gens.quiz["placebo"].Z_[0], (pmaps["placebo"][gens.quiz["placebo"].users_[0]]
                                                        - gens.quiz["placebo"].mean_) / gens.quiz["placebo"].std_)


def test_ranker_trains_and_ranks_with_tiebreak():
    _, users, _, tr, t_val = setup()
    R, V = H.partition_users(tr)
    gens, pmaps, cat = gens_for(tr, users)
    gens.fit(tr[tr["userid"].isin(set(R))], cat, pmaps)
    fr = H.build_groups(gens, H.cold_queries(tr, R, "k0"), "k0", ["personality"])["personality"]
    cols = H.features("k0", "personality")
    b = H.train_ranker(fr, cols, H.params(7, 5, 42), 5)
    recs = H.rank(fr, b, cols)
    assert all(len(v) == 10 for v in recs.values())

    class Const:
        def predict(self, X):
            return np.zeros(len(X))
    f = pd.DataFrame({"userid": ["a"] * 3, "movieId": [30, 10, 20], **{c: 0.0 for c in cols}})
    assert H.rank(f, Const(), cols)["a"] == [10, 20, 30]


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_verify_frozen_refuses(tmp_path):
    with pytest.raises(RuntimeError):
        H.verify_frozen(tmp_path / "configs" / "x.json", tmp_path)
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "configs").mkdir()
    art = tmp_path / "model.txt"
    art.write_text("m")
    man = tmp_path / "configs" / "x.json"
    man.write_text(json.dumps({"artifact_sha256": {"model.txt": H.sha256_path(art)}}))
    (tmp_path / ".gitignore").write_text("model.txt\n")
    with pytest.raises(RuntimeError, match="belum di-commit"):
        H.verify_frozen(man, tmp_path)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "f")
    assert H.verify_frozen(man, tmp_path)["artifact_sha256"]
    art.write_text("berubah")
    with pytest.raises(RuntimeError, match="hash"):
        H.verify_frozen(man, tmp_path)
    art.write_text("m")
    (tmp_path / "baru.py").write_text("x")
    with pytest.raises(RuntimeError, match="tidak bersih"):
        H.verify_frozen(man, tmp_path)
