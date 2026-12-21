"""Tes reranker LLM, skor pointwise ya/tidak (CPU, tanpa GPU; tokenizer lokal dipakai jika ada di cache)."""

from __future__ import annotations

import numpy as np
import pytest

from personarec import llm_rerank as L

TRAITS = [5.0, 2.0, 3.0, 2.5, 6.5]


def test_template_hash_pinned():
    assert L.template_sha256() == L.TEMPLATE_SHA256


def test_prompt_single_film_traits_context():
    p = L.build_prompt(TRAITS, [("Ctx (1999)", "Action", 4.5)], ("Film (2000)", "Drama|Comedy"))
    assert "openness 5.0" in p and "extraversion 6.5" in p
    assert "- Ctx (1999) (Action): 4.5" in p
    assert "Candidate movie: Film (2000) (Drama, Comedy)\n" in p
    assert p.endswith("Would this user enjoy this movie? Answer Yes or No.")


def test_prompt_without_context_and_bad_traits():
    p = L.build_prompt(TRAITS, [], ("Film (2000)", "(no genres listed)"))
    assert L.NO_CONTEXT.strip() in p and L.CONTEXT_HEADER.strip() not in p
    assert "Candidate movie: Film (2000)\n" in p
    with pytest.raises(ValueError):
        L.build_prompt(TRAITS[:4], [], ("Film", "Drama"))


def test_make_prompts_one_per_candidate_in_hybrid_order():
    info = {1: ("Known (2001)", "Drama"), **{m: (f"F{m}", "Drama") for m in range(100, 119)}}
    cands = list(range(100, 119)) + [999]
    ps = L.make_prompts(TRAITS, [(1, 4.0)], cands, info)
    assert len(ps) == L.K_IN
    assert "Candidate movie: F100 (Drama)" in ps[0] and "Candidate movie: Unknown title" in ps[-1]
    assert all("- Known (2001) (Drama): 4.0" in p for p in ps)
    assert len({p.split("Candidate movie:")[0] for p in ps}) == 1        # konteks dan sifat sama untuk semua film
    with pytest.raises(ValueError):
        L.make_prompts(TRAITS, [], cands[:19], info)


def test_prompts_carry_no_position_information():
    info = {m: (f"F{m}", "Drama") for m in range(100, 120)}
    c = list(range(100, 120))
    a = dict(zip(c, L.make_prompts(TRAITS, [], c, info)))
    b = dict(zip(c[::-1], L.make_prompts(TRAITS, [], c[::-1], info)))
    assert a == b                                                         # prompt film tidak bergantung urutan


def test_check_prompt_inputs():
    c = list(range(20))
    L.check_prompt_inputs([100], c, {5: 4.0}, {200})              # target boleh jadi kandidat
    with pytest.raises(AssertionError):
        L.check_prompt_inputs([5], c, {5: 4.0}, set())             # konteks memuat target
    with pytest.raises(AssertionError):
        L.check_prompt_inputs([], c[:19] + [0], {}, set())         # duplikat
    with pytest.raises(AssertionError):
        L.check_prompt_inputs([], c, {}, {3})                      # film dikeluarkan


def test_yes_scores_normalized_over_yes_no():
    s = L.yes_scores(np.array([[2.0, 2.0], [5.0, 0.0], [-1.0, 3.0]]))
    assert np.isclose(np.exp(s[0]), 0.5) and s[1] > s[0] > s[2]
    assert np.all(s <= 0)
    with pytest.raises(ValueError):
        L.yes_scores(np.zeros((2, 3)))


def test_rerank_order_and_tie_break_by_hybrid_rank():
    ids = list(range(100, 120))
    s = np.zeros(20)
    s[7], s[3] = 2.0, 1.0
    out = L.rerank(ids, s)
    assert out[:2] == [107, 103] and out[2:] == [100, 101, 102, 104, 105, 106, 108, 109]
    assert len(out) == L.K_OUT and len(set(out)) == L.K_OUT and set(out) <= set(ids)


def test_batch_size_locked():
    assert L.BATCH_SIZE == 4
    assert L.batches(10) == [(0, 4), (4, 8), (8, 10)]
    with pytest.raises(ValueError):
        L.batches(10, bs=8)


def test_check_not_started(tmp_path):
    L.check_not_started(tmp_path / "a.json")
    (tmp_path / "x.started").write_text("x")
    with pytest.raises(RuntimeError):
        L.check_not_started(tmp_path / "a.json", tmp_path / "x.started")


def test_answers_single_tokens_with_local_tokenizer():
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained(L.MODEL_ID, revision=L.REVISION, local_files_only=True)
    except Exception:
        pytest.skip("tokenizer Qwen3.5-2B tidak ada di cache lokal")
    ids = L.answer_token_ids(tok)
    assert len(set(ids)) == 2
    assert L.chat_text(tok, "hi").endswith("<think>\n\n</think>\n\n")    # non-thinking


def test_answer_logits_fp32_resolves_bf16_ties():
    torch = pytest.importorskip("torch")
    w = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    h = torch.tensor([[20.01, 0.0], [20.04, 0.0]])
    bf = (h.bfloat16() @ w.bfloat16().T).float()                          # jalur bf16: kedua baris seri
    assert bf[0, 0] == bf[1, 0]
    fp = L.answer_logits(h, w)
    assert fp.dtype == torch.float32 and fp[1, 0] > fp[0, 0]
    assert L.ANSWER_LOGITS_DTYPE == "float32"
