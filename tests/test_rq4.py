"""F2 on a toy vocabulary: chance baseline, document filter and validity check. Nothing is downloaded."""

import json

import pytest

from src import rq4_overlap as rq4

SELECTED = [
    {"term": "great", "label": 1, "chi2": 9.0},
    {"term": "bad", "label": 0, "chi2": 8.0},
    {"term": "fine", "label": 1, "chi2": 4.0},
    {"term": "dull", "label": 0, "chi2": 2.0},
    {"term": "rare", "label": 0, "chi2": 1.0},
]


def entry(i: int, tokens: list[str], scores: list, version: str = "original") -> dict:
    return {"id": i, "version": version, "tokens": tokens, "scores": scores, "predicted": 0, "proba": 0.9, "meta": {}}


def entries() -> list[dict]:
    words = ["Great", "bad", "fine", "dull", "rare"]
    return [
        entry(1, words, [0.9, -0.8, 0.4, 0.2, 0.1]),
        entry(2, words, [0.9, -0.8, 0.4, 0.2, 0.1]),
        entry(3, words, [0.9, -0.8, 0.4, 0.2, None]),
    ]


def test_word_attribution_is_absolute_and_averaged_within_a_document_first():
    result = rq4.word_attributions([entry(1, ["Bad", "bad", "bad"], [-0.2, 0.4, None]), entry(2, ["bad"], [0.5])])
    value, documents = result["bad"]
    assert documents == 2 and value == pytest.approx((0.3 + 0.5) / 2)


def test_null_scores_do_not_count_towards_the_three_documents():
    result = rq4.compare(SELECTED, entries(), ks=(2,))
    assert result["shared_vocabulary_size"] == 4  # "rare" has a score in two documents only
    assert "rare" not in {row["term"] for row in result["words"]}


def test_chance_is_k_over_the_shared_vocabulary():
    result = rq4.compare(SELECTED, entries(), ks=(2, 4, 50))
    assert result["top_k"][0] == {"k": 2, "overlap": 1.0, "chance": 0.5}
    assert result["top_k"][1] == {"k": 4, "overlap": None, "chance": None}
    assert result["top_k"][2] == {"k": 50, "overlap": None, "chance": None}
    assert result["spearman"] == pytest.approx(1.0)


def test_overlap_of_reversed_rankings_is_zero():
    chi2 = {"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}
    assert rq4.topk_overlap(chi2, {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}, 2)["overlap"] == 0.0


def test_a_term_selected_for_two_classes_keeps_its_larger_value():
    assert rq4.selected_chi2([{"term": "x", "chi2": 2.0}, {"term": "x", "chi2": 5.0}]) == {"x": 5.0}


def test_validity_check_passes_and_fails_on_the_floor():
    chi2 = {"great": 9.0, "bad": 8.0, "fine": 4.0, "dull": 2.0, "rare": 1.0}
    agreeing = {"great": 0.9, "bad": -0.8, "fine": 0.4, "dull": -0.2, "rare": -0.1}
    good = rq4.validity_check(SELECTED, chi2, agreeing)
    assert good["passed"] and good["selected_terms"]["sign_agreement"] == 1.0
    reversed_ = {"great": 0.1, "bad": -0.2, "fine": 0.4, "dull": -0.8}
    bad = rq4.validity_check(SELECTED, chi2, reversed_)
    assert not bad["passed"] and bad["selected_terms"]["n_not_in_e2_vocabulary"] == 1


def test_only_original_entries_are_read(tmp_path):
    path = tmp_path / "e.json"
    documents = entries() + [entry(1, ["bad"], [5.0], version="revised")]
    path.write_text(json.dumps({"documents": documents}), encoding="utf-8")
    assert [e["id"] for e in rq4.load_entries(path)] == [1, 2, 3]


def test_tokens_that_are_not_words_are_refused(tmp_path):
    path = tmp_path / "e.json"
    path.write_text(json.dumps({"documents": [entry(1, ["##ing!"], [0.1])]}), encoding="utf-8")
    with pytest.raises(ValueError, match="word_spans"):
        rq4.load_entries(path)


def test_sample_files_replace_the_e6_files():
    assert rq4.source_paths("sentiment", None)["integrated_gradients"].name == "e6_ig_distilbert_pad_steps50.json"
    assert rq4.source_paths("sentiment", 200)["occlusion"].name == "sample200_occlusion_distilbert.json"
    assert rq4.source_paths("ag_news", 200)["occlusion"].name == "sample200_ag_news_occlusion_distilbert.json"
    with pytest.raises(ValueError):
        rq4.source_paths("ag_news", None)
