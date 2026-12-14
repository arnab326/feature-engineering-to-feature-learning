"""Tests for src/data.py on a tiny inline fixture; nothing is downloaded."""

from pathlib import Path

import pytest

from src import data

HEADER = "Sentiment\tText\n"
PAIRED_HEADER = "Sentiment\tText\tbatch_id\n"


def _write(path: Path, content: str) -> None:
    """Return nothing; write one fixture file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a miniature repository with one or two pairs per split."""
    for index, split in enumerate(data.SPLITS):
        a, b = 10 * index + 1, 10 * index + 2
        originals = [("Positive", f"{split} a very good film indeed today"), ("Negative", f"{split} dull<br />plot")]
        revised = [("Positive", f"{split} lively plot"), ("Negative", f"{split} a very bad film indeed today")]
        # the paired copy of one original differs slightly, as in the real data
        paired_first = originals[0][1].replace("indeed today", "indeed<br />today")
        sentiment = tmp_path / "sentiment"
        _write(sentiment / "orig" / f"{split}.tsv", HEADER + "".join(f"{l}\t{t}\n" for l, t in originals))
        _write(sentiment / "new" / f"{split}.tsv", HEADER + "".join(f"{l}\t{t}\n" for l, t in revised))
        _write(
            sentiment / "combined" / "paired" / f"{split}_paired.tsv",
            PAIRED_HEADER
            + f"Positive\t{paired_first}\t{a}\nNegative\t{revised[1][1]}\t{a}\n"
            + f"Negative\t{originals[1][1]}\t{b}\nPositive\t{revised[0][1]}\t{b}\n",
        )
    return tmp_path


def test_clean() -> None:
    """Return nothing; break tags and extra whitespace go, all else stays."""
    assert data.clean('  Great!<br /><br/>  "So" <i>good</i>\n') == 'Great! "So" <i>good</i>'


def test_load_split_aligns_pairs(repo: Path) -> None:
    """Return nothing; both versions share ids in order and have opposite labels."""
    texts, labels, ids = data.load_split("train", "original", repo)
    revised_texts, revised_labels, revised_ids = data.load_split("train", "revised", repo)
    assert ids == revised_ids == [1, 2]
    assert labels == [1, 0] and revised_labels == [0, 1]
    assert texts[1] == "train dull plot"
    assert revised_texts[0] == "train a very bad film indeed today"


def test_assertions_pass(repo: Path) -> None:
    """Return nothing; a well-formed fixture passes both assertions."""
    loaded = data.load_all(repo)
    assert "passed" in data.assert_pairing(loaded)
    assert "passed" in data.assert_no_leakage(loaded)


def test_leakage_fails_on_shared_id(repo: Path) -> None:
    """Return nothing; an id in two splits is rejected."""
    loaded = data.load_all(repo)
    for version in data.VERSIONS:
        texts, labels, _ = loaded[("dev", version)]
        loaded[("dev", version)] = (texts, labels, [1, 2])
    with pytest.raises(AssertionError, match="both train and dev"):
        data.assert_no_leakage(loaded)


def test_leakage_fails_on_test_id_mismatch(repo: Path) -> None:
    """Return nothing; differing test ids between versions are rejected."""
    loaded = data.load_all(repo)
    texts, labels, _ = loaded[("test", "revised")]
    loaded[("test", "revised")] = (texts, labels, [21, 99])
    with pytest.raises(AssertionError, match="differ"):
        data.assert_no_leakage(loaded)


def test_pairing_fails_on_unflipped_label(repo: Path) -> None:
    """Return nothing; a revision with its original's label is rejected."""
    loaded = data.load_all(repo)
    texts, _, ids = loaded[("train", "revised")]
    loaded[("train", "revised")] = (texts, loaded[("train", "original")][1], ids)
    with pytest.raises(AssertionError, match="same label"):
        data.assert_pairing(loaded)


def test_download_skips_existing_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Return nothing; a second download fetches nothing."""
    calls = []

    def fake_fetch(url: str, target: Path) -> None:
        calls.append(url)
        Path(target).write_text("x", encoding="utf-8")

    monkeypatch.setattr(data.urllib.request, "urlretrieve", fake_fetch)
    data.download_raw(tmp_path)
    data.download_raw(tmp_path)
    assert len(calls) == len(data.FILES)


def test_small_helpers() -> None:
    """Return nothing; truncation and difference marking behave on small input."""
    assert data.truncation_percent([100, 256, 257, 500], 256) == 50.0
    left, right = data.mark_differences("a good <film>", "a bad <film>")
    assert ">good</mark>" in left and ">bad</mark>" in right and "&lt;film&gt;" in left


def test_recovers_pair_when_paired_file_holds_wrong_original(repo: Path) -> None:
    """Return nothing; an unrelated paired entry is bridged through the revision."""
    path = repo / "sentiment" / "combined" / "paired" / "train_paired.tsv"
    wrong = path.read_text(encoding="utf-8").replace("train a very good film indeed<br />today", "unrelated show")
    path.write_text(wrong, encoding="utf-8")
    original = "train a very good film indeed today"
    revised = repo / "sentiment" / "new" / "train.tsv"
    old = "train a very bad film indeed today"
    for target in (path, revised):
        near = target.read_text(encoding="utf-8").replace(old, " ".join([original] * 3).replace("good", "bad", 1))
        target.write_text(near, encoding="utf-8")
    source = repo / "sentiment" / "orig" / "train.tsv"
    source.write_text(source.read_text(encoding="utf-8").replace(original, " ".join([original] * 3)), encoding="utf-8")
    _, _, ids = data.load_split("train", "original", repo)
    assert ids == [1, 2]
    assert data.inexact_originals(repo)["train"] == [1]


def test_unmatchable_original_raises(repo: Path) -> None:
    """Return nothing; an original close to nothing in its split is rejected."""
    source = repo / "sentiment" / "orig" / "train.tsv"
    source.write_text(HEADER + "Positive\tsomething else entirely\nNegative\ttrain dull<br />plot\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no paired entry"):
        data.load_split("train", "original", repo)
