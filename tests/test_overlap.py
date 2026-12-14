"""Tests for src/overlap.py on hand-made pairs and small fake explanation files; nothing is downloaded."""

import json
from pathlib import Path

import pytest

from src import overlap

# A hand-made pair whose edits can be checked by eye:
#   original: The(0) plot(1) was(2) great(3) and(4) the(5) acting(6) was(7) superb(8) overall(9)
#   revised:  The    plot    was    dull     and    the    acting    was    poor     -
# "great" and "superb" were replaced, "overall" was deleted.
ORIGINAL = "The plot was great, and the acting was superb overall."
REVISED = "The plot was dull, and the acting was poor."


def test_edit_spans_on_a_pair_checked_by_eye() -> None:
    """Return nothing; replaced and deleted words are found, kept words are not."""
    assert overlap.words(ORIGINAL)[3] == "great" and overlap.words(ORIGINAL)[8] == "superb"
    assert overlap.edit_spans(overlap.words(ORIGINAL), overlap.words(REVISED)) == [3, 8, 9]


def test_insertions_have_no_original_position() -> None:
    """Return nothing; a word added by the revision marks nothing in the original."""
    assert overlap.edit_spans(["a", "good", "film"], ["a", "not", "good", "film"]) == []


def test_common_words_are_not_junked_in_long_reviews() -> None:
    """Return nothing; a frequent word replaced in a long review is still found (autojunk is off)."""
    original = ["the", "film"] * 150 + ["was", "good"]
    revised = ["the", "film"] * 150 + ["was", "bad"]
    assert overlap.edit_spans(original, revised) == [301]


def test_top_k_breaks_ties_by_position_and_skips_unscored() -> None:
    """Return nothing; equal scores keep their order and None never ranks."""
    assert overlap.top_k([0.1, None, 0.5, 0.5, -1.0], 3) == [2, 3, 0]


def test_edit_overlap_at_k() -> None:
    """Return nothing; hits are divided by min(k, number of scored spans)."""
    scores = [0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.8, -0.5]  # top-2 are positions 3 and 8
    assert overlap.edit_overlap_at_k(scores, [3, 8, 9], 2) == 1.0
    assert overlap.edit_overlap_at_k(scores, [3, 8, 9], 5) == pytest.approx(2 / 3)
    assert overlap.edit_overlap_at_k(scores[:9] + [None], [9], 5) is None  # the only edit is unscored


@pytest.mark.parametrize(("n_words", "n_spans", "k"), [(10, 3, 5), (200, 12, 10), (50, 40, 5), (4, 2, 10)])
def test_analytic_chance_matches_random_draws(n_words: int, n_spans: int, k: int) -> None:
    """Return nothing; the analytic baseline is within sampling error of 1000 seeded draws."""
    analytic = overlap.chance_baseline(n_words, n_spans, k)
    assert overlap.sampled_chance(n_words, n_spans, k) == pytest.approx(analytic, abs=0.03)


def test_chance_is_one_when_every_word_was_edited() -> None:
    """Return nothing; with nothing left unedited, any top-k overlaps fully."""
    assert overlap.chance_baseline(10, 10, 5) == 1.0


def _write_sources(results_dir: Path, document: dict, scores: list[float | None]) -> None:
    """Return nothing; write one fake E6 file per source holding the document's two versions."""
    for _, _, name in overlap.SOURCES:
        entries = [
            {"id": document["id"], "version": version, "tokens": overlap.words(document[version]), "scores": scores}
            for version in ("original", "revised")
        ]
        (results_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (results_dir / name).write_text(json.dumps({"documents": entries}), encoding="utf-8")


def test_overlap_table_end_to_end(tmp_path: Path) -> None:
    """Return nothing; one row per source and k, with the values worked out by hand."""
    document = {"id": 7, "original": ORIGINAL, "revised": REVISED}
    _write_sources(tmp_path, document, [0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.8, -0.5])
    table = overlap.overlap_table([document], tmp_path)
    assert list(table.columns) == overlap.COLUMNS and len(table) == len(overlap.SOURCES) * len(overlap.KS)
    at5 = table[table["k"] == 5].iloc[0]
    assert at5["overlap"] == pytest.approx(2 / 3)  # positions 3 and 8 are in the top-5; 9 is not
    assert at5["chance"] == pytest.approx(5 * 3 / 10 / 3)
    assert (at5["n_words"], at5["n_spans"]) == (10, 3)


def test_mismatched_words_fail_loudly(tmp_path: Path) -> None:
    """Return nothing; an explanation whose words differ from the document raises."""
    document = {"id": 7, "original": ORIGINAL, "revised": REVISED}
    _write_sources(tmp_path, {**document, "original": REVISED}, [0.0] * 9)
    with pytest.raises(ValueError, match="words differ"):
        overlap.overlap_table([document], tmp_path)
