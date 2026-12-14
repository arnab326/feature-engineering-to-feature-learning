"""Shared fixtures; nothing is downloaded."""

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
    root = tmp_path / "repo"
    for index, split in enumerate(data.SPLITS):
        a, b = 10 * index + 1, 10 * index + 2
        originals = [("Positive", f"{split} a very good film indeed today"), ("Negative", f"{split} dull<br />plot")]
        revised = [("Positive", f"{split} lively plot"), ("Negative", f"{split} a very bad film indeed today")]
        # the paired copy of one original differs slightly, as in the real data
        paired_first = originals[0][1].replace("indeed today", "indeed<br />today")
        sentiment = root / "sentiment"
        _write(sentiment / "orig" / f"{split}.tsv", HEADER + "".join(f"{l}\t{t}\n" for l, t in originals))
        _write(sentiment / "new" / f"{split}.tsv", HEADER + "".join(f"{l}\t{t}\n" for l, t in revised))
        _write(
            sentiment / "combined" / "paired" / f"{split}_paired.tsv",
            PAIRED_HEADER
            + f"Positive\t{paired_first}\t{a}\nNegative\t{revised[1][1]}\t{a}\n"
            + f"Negative\t{originals[1][1]}\t{b}\nPositive\t{revised[0][1]}\t{b}\n",
        )
    return root
