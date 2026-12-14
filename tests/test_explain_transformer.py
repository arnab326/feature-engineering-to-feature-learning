"""Tests for src/explain_transformer.py with a tiny random DistilBERT; nothing is downloaded."""

import math
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from src import explain_linear, explain_transformer

from tests.conftest import TINY_MAX_LENGTH as MAX_LENGTH


@pytest.fixture
def tiny(tiny_dir: Path):
    """Return (model, fast tokeniser) for the tiny random DistilBERT."""
    return explain_transformer.load_model(tiny_dir)


def test_subwords_are_summed_into_words() -> None:
    """Return nothing; subwords add up per word, specials and punctuation are unassigned, unseen words are None."""
    offsets = [(0, 0), (0, 4), (4, 6), (6, 7), (8, 11), (0, 0)]  # [CLS] goo dly ! bad [SEP]
    scores = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    words, unassigned = explain_transformer.aggregate_to_words(offsets, scores, [(0, 6), (8, 11), (12, 16)])
    assert words == [3.0, 8.0, None]
    assert unassigned == 20.5


def test_a_subword_crossing_words_is_shared() -> None:
    """Return nothing; a token over two word spans gives each half, so nothing is lost."""
    words, unassigned = explain_transformer.aggregate_to_words([(0, 7)], [6.0], [(0, 3), (4, 7)])
    assert words == [3.0, 3.0] and unassigned == 0.0


def test_baseline_keeps_cls_and_sep(tiny) -> None:
    """Return nothing; only non-special tokens become [PAD] or [MASK]."""
    _, tokenizer = tiny
    encoded = tokenizer("good film", return_special_tokens_mask=True, return_tensors="pt")
    for name, fill in (("pad", tokenizer.pad_token_id), ("mask", tokenizer.mask_token_id)):
        ids = explain_transformer.baseline_ids(encoded["input_ids"], encoded["special_tokens_mask"], tokenizer, name)[0].tolist()
        assert ids == [tokenizer.cls_token_id, fill, fill, tokenizer.sep_token_id]
    with pytest.raises(ValueError):
        explain_transformer.baseline_ids(encoded["input_ids"], encoded["special_tokens_mask"], tokenizer, "zeros")


@pytest.mark.parametrize("baseline", explain_transformer.BASELINES)
def test_output_has_the_shared_format_and_adds_up(tiny, baseline: str) -> None:
    """Return nothing; same words as the linear module, target = prediction, totals match the delta."""
    model, tokenizer = tiny
    text = "Don't, a good film!"
    result = explain_transformer.explain_document(model, tokenizer, text, baseline=baseline, n_steps=20)
    meta = result["meta"]
    assert result["tokens"] == [text[s:e] for s, e in explain_linear.word_spans(text)]
    assert len(result["scores"]) == len(result["tokens"]) and None not in result["scores"]
    with torch.no_grad():
        logits = model(**tokenizer(text, return_tensors="pt")).logits[0]
    assert meta["target"] == result["predicted"] == int(logits.argmax())
    assert result["proba"] == pytest.approx(float(torch.softmax(logits, -1)[result["predicted"]]), abs=1e-6)
    total = sum(result["scores"]) + meta["unassigned"]
    gap = meta["logit_target"] - meta["baseline_logit_target"]
    assert math.isfinite(meta["convergence_delta"])
    assert total - gap == pytest.approx(meta["convergence_delta"], abs=1e-5)


def test_words_past_the_truncation_point_score_none(tiny) -> None:
    """Return nothing; words the model never read get None and the result says it was truncated."""
    model, tokenizer = tiny
    text = " ".join(["good"] * 20)
    result = explain_transformer.explain_document(model, tokenizer, text, n_steps=5)
    assert result["meta"]["truncated"]
    assert None not in result["scores"][: MAX_LENGTH - 2]  # [CLS] and [SEP] take two of the positions
    assert result["scores"][MAX_LENGTH - 2 :] == [None] * (20 - (MAX_LENGTH - 2))


def test_two_runs_are_identical(tiny) -> None:
    """Return nothing; the explanation is deterministic."""
    model, tokenizer = tiny
    first = explain_transformer.explain_document(model, tokenizer, "a dull plot, bad film", n_steps=10)
    second = explain_transformer.explain_document(model, tokenizer, "a dull plot, bad film", n_steps=10)
    assert first == second


def test_slow_tokeniser_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Return nothing; without offsets the words cannot be recovered, so loading fails."""
    slow = type("SlowTokenizer", (), {"is_fast": False})()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: slow)
    with pytest.raises(ValueError, match="fast tokeniser"):
        explain_transformer.load_model(tmp_path)


def test_selection_runs_ig_on_both_versions(tiny) -> None:
    """Return nothing; the E6 helper gives IG entries for each version with the shared format."""
    from tests.test_explain_linear import SELECTION

    model, tokenizer = tiny
    entries = explain_linear.explain_selection(lambda t: explain_transformer.explain_document(model, tokenizer, t, n_steps=5), SELECTION)
    assert [e["version"] for e in entries] == ["original", "revised"] * 2
    assert all(e["meta"]["method"] == "layer_integrated_gradients" and len(e["tokens"]) == len(e["scores"]) for e in entries)
