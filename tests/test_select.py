"""F1 on tiny hand-made corpora whose contingency counts can be checked by eye. Nothing is downloaded."""

import json

import numpy as np
import pytest

from src import select

# 4 reviews, 2 per class. "good" is in both positive and neither negative; "film" is in all four.
TEXTS = ["a good film", "good good film", "a bad film", "dull film 1"]
LABELS = [1, 1, 0, 0]
NAMES = {0: "negative", 1: "positive"}


def statistics() -> dict:
    return select.class_statistics(TEXTS, LABELS, [0, 1])


def value(stats: dict, term: str, label: int) -> float:
    return float(stats["chi2"][label][stats["terms"].index(term)])


def test_counts_are_document_presence_not_frequency():
    stats = statistics()
    j = stats["terms"].index("good")
    assert stats["with_term"][j] == 2  # "good good film" counts once
    assert list(stats["in_class"][:, j]) == [0, 2]


def test_chi_square_matches_the_2x2_table_by_hand():
    stats = statistics()
    # good, positive: A=2 B=0 C=0 D=2, so 4 * (2*2 - 0)^2 / (2*2*2*2) = 4 (sklearn's chi2 would say 2)
    assert value(stats, "good", 1) == pytest.approx(4.0)
    assert value(stats, "good", 0) == pytest.approx(4.0)  # the same table seen from the other class
    # bad, negative: A=1 B=0 C=1 D=2, so 4 * (1*2 - 0)^2 / (1*3*2*2) = 4/3
    assert value(stats, "bad", 0) == pytest.approx(4 / 3)
    # a: one positive, one negative review, no association
    assert value(stats, "a", 1) == 0.0
    # film is everywhere: the "term absent" row is empty
    assert value(stats, "film", 1) == 0.0


def test_words_are_the_explanation_words():
    assert {"a", "1"} <= set(statistics()["terms"])


def test_two_classes_split_terms_by_direction():
    rows = select.top_terms(statistics(), NAMES, top=10)
    by_class = {name: [r["term"] for r in rows if r["class"] == name] for name in NAMES.values()}
    assert by_class["positive"] == ["good"]
    assert by_class["negative"] == ["1", "bad", "dull"]  # equal chi-square, ties by term
    assert [r["rank"] for r in rows if r["class"] == "negative"] == [1, 2, 3]
    assert not {"a", "film"} & {r["term"] for r in rows}


def test_four_classes_are_ranked_one_against_the_rest():
    names = {0: "world", 1: "sports", 2: "business", 3: "sci_tech"}
    texts = ["war the", "war talks", "goal the", "goal match", "stock the", "stock bank", "chip the", "chip code"]
    stats = select.class_statistics(texts, [0, 0, 1, 1, 2, 2, 3, 3], sorted(names))
    rows = select.top_terms(stats, names, top=1)
    assert [(r["class"], r["term"]) for r in rows] == [
        ("world", "war"), ("sports", "goal"), ("business", "stock"), ("sci_tech", "chip"),
    ]
    assert np.allclose([r["chi2"] for r in rows], 8.0)  # 8 * (2*6)^2 / (2*6*2*6)


def test_missing_class_is_refused():
    with pytest.raises(ValueError):
        select.class_statistics(TEXTS, [1, 1, 1, 1], [0, 1])


def test_more_rows_than_the_training_split_fails_loudly():
    with pytest.raises(AssertionError, match="LEAKAGE"):
        select.selection("sentiment", TEXTS, LABELS, TEXTS[:3])


def test_a_document_outside_the_training_split_fails_loudly():
    with pytest.raises(AssertionError, match="LEAKAGE"):
        select.selection("sentiment", TEXTS[:3] + ["a test review"], LABELS, TEXTS)


def test_outputs_are_written_and_identical_on_a_second_run(tmp_path):
    content = select.selection("sentiment", TEXTS, LABELS, TEXTS)
    assert content["vocabulary_size"] == 6 and content["class_counts"] == {"negative": 2, "positive": 2}
    paths = select.write_outputs(content, tmp_path)
    assert [p.name for p in paths] == [
        "chi2_selected_sentiment.json", "chi2_sentiment_negative.png", "chi2_sentiment_positive.png",
    ]
    first = paths[0].read_bytes()
    select.write_outputs(select.selection("sentiment", TEXTS, LABELS, TEXTS), tmp_path)
    assert paths[0].read_bytes() == first
    assert json.loads(first)["terms"] == content["terms"]
