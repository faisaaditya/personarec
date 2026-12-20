"""Tes sintetis demo statis (docs/demo.md): skoring TIPI, tingkat, 243 profil, isi profiles.json."""

import json

import numpy as np
import pytest

from personarec import demo as D
from personarec.quiz import TRAITS
from personarec.quiz_levels import fit_levels


@pytest.fixture
def levels():
    rng = np.random.default_rng(0)
    X = rng.integers(2, 15, size=(300, 5)) / 2          # skor TIPI 1-7, langkah 0,5
    return fit_levels(X, 3)


def test_each_trait_has_one_plain_and_one_reversed_item():
    nums = sorted(n for n, *_ in D.TIPI_ITEMS)
    assert nums == list(range(1, 11))
    pairs = {t: D.trait_items(t) for t in TRAITS}
    assert pairs == {"extraversion": (1, 6), "agreeableness": (7, 2), "conscientiousness": (3, 8),
                     "emotional_stability": (9, 4), "openness": (5, 10)}


def test_trait_score_reverses_and_averages():
    assert D.trait_score(7, 1) == 7.0
    assert D.trait_score(1, 7) == 1.0
    assert D.trait_score(5, 4) == 4.5
    assert D.trait_score(None, 4) is None
    assert D.trait_score(5, None) is None
    with pytest.raises(ValueError):
        D.trait_score(0, 4)
    with pytest.raises(ValueError):
        D.trait_score(4.5, 4)


def test_tipi_scores_maps_items_to_traits():
    ans = {1: 6, 6: 2, 2: 3, 7: 5, 3: 7, 8: 1, 4: 2, 9: 6, 5: 4, 10: 4}
    sc = D.tipi_scores(ans)
    assert sc == {"openness": 4.0, "agreeableness": 5.0, "emotional_stability": 6.0,
                  "conscientiousness": 7.0, "extraversion": 6.0}
    with pytest.raises(ValueError):
        D.tipi_scores({11: 3})


def test_blank_or_half_answered_trait_gets_middle_level(levels):
    assert D.profile_from_answers(levels, {}) == "11111"
    one_item = {5: 7}                                   # openness: hanya butir biasa diisi
    assert D.tipi_scores(one_item)["openness"] is None
    assert D.profile_from_answers(levels, one_item)[TRAITS.index("openness")] == "1"


def test_trait_level_matches_levels_rule_including_ties(levels):
    for j, t in enumerate(TRAITS):
        for s in np.arange(1, 7.5, 0.5):
            assert D.trait_level(levels, t, float(s)) == levels.level(np.full(5, s))[j]
        q1, q2 = levels.cuts[j]
        assert D.trait_level(levels, t, float(q1)) == 0          # sama dengan batas -> tingkat bawah
        assert D.trait_level(levels, t, float(q2)) == 1


def test_level_table_agrees_with_scoring(levels):
    tab = D.level_table(levels)
    for t in TRAITS:
        assert len(tab[t]) == 8 and all(len(r) == 8 for r in tab[t])
        for p in range(8):
            for r in range(8):
                want = D.trait_level(levels, t, D.trait_score(p or None, r or None))
                assert tab[t][p][r] == want
        assert all(tab[t][0][r] == D.MIDDLE for r in range(8))
        assert all(tab[t][p][0] == D.MIDDLE for p in range(8))


def test_all_profiles_are_243_median_vectors(levels):
    prof = D.all_profiles(levels)
    assert len(prof) == 243 and len(set(prof)) == 243
    for key, vec in prof.items():
        lv = [int(c) for c in key]
        assert np.array_equal(vec, levels.values[np.arange(5), lv])
    assert D.profile_key((0, 1, 2, 0, 1)) == "01201"
    with pytest.raises(ValueError):
        D.profile_key((0, 3, 0, 0, 0))
    with pytest.raises(ValueError):
        D.all_profiles(fit_levels(np.random.default_rng(1).normal(size=(50, 5)), 5))


def test_every_answer_pattern_lands_on_a_built_profile(levels):
    prof = D.all_profiles(levels)
    rng = np.random.default_rng(3)
    for _ in range(500):
        ans = {n: (None if rng.random() < 0.2 else int(rng.integers(1, 8))) for n in range(1, 11)}
        assert D.profile_from_answers(levels, ans) in prof


def test_demo_payload_checks_lists_and_is_json(levels):
    keys = list(D.all_profiles(levels))
    hybrid = {k: list(range(1, 11)) for k in keys}
    pop = list(range(11, 21))
    movies = {m: (f"Film {m} (1999)", "Drama") for m in range(1, 21)}
    out = D.demo_payload(levels, hybrid, pop, movies, {"model": "x"})
    back = json.loads(json.dumps(out))
    assert len(back["hybrid"]) == 243 and back["popularity"] == pop
    assert set(back["movies"]) == {str(m) for m in range(1, 21)}
    assert back["level_table"]["openness"][0][0] == D.MIDDLE
    assert "userid" not in json.dumps(back)
    with pytest.raises(AssertionError):
        D.demo_payload(levels, {k: hybrid[k] for k in keys[:-1]}, pop, movies, {})
    with pytest.raises(AssertionError):
        D.demo_payload(levels, {**hybrid, keys[0]: [1] * 10}, pop, movies, {})
    with pytest.raises(AssertionError):
        D.demo_payload(levels, hybrid, pop, {m: movies[m] for m in range(1, 20)}, {})
