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


TINY_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "good", "bad", "film", "plot", "dull", "great", "##ly", "!", ",", "'", "t", "don"]
TINY_MAX_LENGTH = 12


@pytest.fixture
def tiny_dir(tmp_path: Path) -> Path:
    """Return the directory of a tiny random DistilBERT with a fast tokeniser."""
    import torch
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

    directory = tmp_path / "tiny_fast"
    directory.mkdir()
    (directory / "vocab.txt").write_text("\n".join(TINY_VOCAB) + "\n", encoding="utf-8")
    DistilBertTokenizerFast(vocab_file=str(directory / "vocab.txt"), model_max_length=TINY_MAX_LENGTH).save_pretrained(directory)
    settings = DistilBertConfig(vocab_size=len(TINY_VOCAB), dim=8, n_layers=1, n_heads=2, hidden_dim=16, max_position_embeddings=16)
    torch.manual_seed(0)
    DistilBertForSequenceClassification(settings).save_pretrained(directory)
    return directory
