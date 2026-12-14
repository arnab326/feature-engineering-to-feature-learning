"""Tests for src/data.py on a tiny inline fixture; nothing is downloaded."""

from pathlib import Path

import pytest

from src import data
from tests.conftest import HEADER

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


def _fake_test_split(n_per_label: int, unchanged: tuple[int, ...] = ()) -> data.Dataset:
    """Return a dataset whose test split has n_per_label ids per label; listed ids are unchanged pairs."""
    ids = list(range(100, 100 + 2 * n_per_label))
    labels = [i % 2 for i in ids]
    originals = [f"review {i}" for i in ids]
    revised = [text if i in unchanged else f"edited {i}" for i, text in zip(ids, originals)]
    return {("test", "original"): (originals, labels, ids), ("test", "revised"): (revised, [1 - y for y in labels], ids)}


def test_selection_is_balanced_seeded_and_skips_unchanged_pairs() -> None:
    """Return nothing; n per label, the same ids every time, never an unchanged pair."""
    dataset = _fake_test_split(30, unchanged=(100, 101, 102))
    first = data.select_documents(dataset, n_per_label=10)
    assert first == data.select_documents(dataset, n_per_label=10) == sorted(first)
    labels = dict(zip(dataset[("test", "original")][2], dataset[("test", "original")][1]))
    assert sorted(labels[i] for i in first) == [0] * 10 + [1] * 10
    assert not {100, 101, 102} & set(first)
    assert first != data.select_documents(dataset, n_per_label=10, seed=21)


def test_selection_refuses_too_few_documents() -> None:
    """Return nothing; a label with fewer than n eligible documents raises."""
    with pytest.raises(ValueError):
        data.select_documents(_fake_test_split(3, unchanged=(100,)), n_per_label=3)


def test_selected_documents_carry_both_versions() -> None:
    """Return nothing; each entry holds its original and revised text with opposite labels."""
    dataset = _fake_test_split(2)
    (entry,) = data.selected_documents(dataset, [101])
    assert entry == {"id": 101, "label": 1, "label_name": "positive", "revised_label": 0, "original": "review 101", "revised": "edited 101"}


def test_clean_news_decodes_broken_entities() -> None:
    """Return nothing; entities without "&", backslashes and links are removed, words are kept."""
    raw = 'Web #39;s No. 1\\band quot;hitquot; AT&amp;T \\$1 &lt;A HREF="x"&gt;IBM&lt;/A&gt; #36;5'
    assert data.clean_news(raw) == 'Web \'s No. 1 band "hit" AT&T $1 IBM $5'


class _Rows:
    """A stand-in for one official AG News split."""

    def __init__(self, n: int, ids=None) -> None:
        """Return nothing; hold n rows, or the selected ids."""
        self.ids = list(range(n)) if ids is None else ids

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.ids)

    def select(self, ids: list[int]) -> "_Rows":
        """Return the chosen rows."""
        return _Rows(0, ids)

    def __getitem__(self, column: str) -> list:
        """Return one column of the rows."""
        return [f"story {i}" for i in self.ids] if column == "text" else [i % 4 for i in self.ids]


def test_ag_news_subset_is_fixed_and_disjoint(monkeypatch) -> None:
    """Return nothing; sizes are 10k/2k/2k, train and dev share no row, and a rerun repeats them."""
    monkeypatch.setattr(data, "_ag_news_rows", lambda split, *a, **k: _Rows(120_000 if split == "train" else 7_600))
    first = data.load_all_ag_news()
    assert data.load_all_ag_news() == first
    assert [len(first[(s, "original")][0]) for s in data.SPLITS] == [10_000, 2_000, 2_000]
    assert "passed" in data.assert_ag_news(first)
    broken = dict(first)
    broken[("dev", "original")] = tuple(part[:2000] for part in first[("train", "original")])
    with pytest.raises(AssertionError):
        data.assert_ag_news(broken)


def test_load_dataset_split_refuses_a_missing_version() -> None:
    """Return nothing; AG News has no revised version and unknown datasets are refused."""
    with pytest.raises(ValueError):
        data.load_dataset_split("ag_news", "test", "revised")
    with pytest.raises(ValueError):
        data.load_dataset_split("imdb", "test")


def test_ag_news_summary_keeps_every_other_key(monkeypatch, tmp_path) -> None:
    """Return nothing; adding AG News leaves the sentiment keys and their text unchanged."""
    monkeypatch.setattr(data.config, "RESULTS_DIR", tmp_path)
    assert data.recorded_ag_news_summary() == {}
    before = data.write_json({"seed": 13, "counts": {"a": 1}}, data.SUMMARY_FILE).read_text(encoding="utf-8")
    path = data.record_ag_news_summary({"seed": 13})
    assert path.read_text(encoding="utf-8").startswith(before[: before.rindex("\n}")])
    assert data.recorded_ag_news_summary() == {"ag_news": {"seed": 13}}
