"""Tests for src/evaluate.py on small inline data; nothing is downloaded."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from src import config, data, evaluate, train_linear

TRUE = [0, 0, 0, 1, 1, 1]
PRED = [0, 1, 0, 1, 1, 0]


@pytest.fixture
def models(repo: Path, tmp_path: Path) -> Path:
    """Return a directory holding both linear pipelines fitted on the miniature data."""
    for variant in train_linear.VARIANTS:
        train_linear.train_variant(variant, repo, tmp_path / "models", tmp_path / "train_results")
    return tmp_path / "models"


def test_compute_metrics_is_consistent() -> None:
    """Return nothing; counts add up and the interval contains the accuracy."""
    result = evaluate.compute_metrics(TRUE, PRED)
    assert result["n"] == sum(map(sum, result["confusion_matrix"])) == len(TRUE)
    assert sum(c["support"] for c in result["per_class"].values()) == len(TRUE)
    low, high = result["accuracy_ci95"]
    assert 0 <= low <= result["accuracy"] <= high <= 1


def test_interval_narrows_with_more_documents() -> None:
    """Return nothing; the same accuracy on more documents gives a tighter interval."""
    wide = evaluate.confidence_interval(0.8, 50)
    narrow = evaluate.confidence_interval(0.8, 500)
    assert wide[0] < narrow[0] < 0.8 < narrow[1] < wide[1]


def test_mcnemar_counts(repo: Path, models: Path) -> None:
    """Return nothing; counts cover every document, and a model never disagrees with itself."""
    a, b = evaluate.find_models(models)
    outcome = evaluate.mcnemar(a, b, "dev", "revised", repo)
    cells = ("both_correct", "only_a_correct", "only_b_correct", "both_wrong")
    assert sum(outcome[key] for key in cells) == outcome["n"]
    assert 0 <= outcome["p_value"] <= 1
    itself = evaluate.mcnemar(a, a, "dev", "revised", repo)
    assert itself["only_a_correct"] == itself["only_b_correct"] == 0
    assert itself["p_value"] == 1.0


def test_mcnemar_swaps_with_the_models() -> None:
    """Return nothing; swapping the two models swaps the discordant counts only."""
    other = [1, 0, 1, 1, 0, 1]
    ab = evaluate.compare_predictions(TRUE, PRED, other)
    ba = evaluate.compare_predictions(TRUE, other, PRED)
    assert (ab["only_a_correct"], ab["only_b_correct"]) == (ba["only_b_correct"], ba["only_a_correct"])
    assert ab["p_value"] == ba["p_value"]


def test_confusion_matrix_figure(tmp_path: Path) -> None:
    """Return nothing; a PNG is written."""
    result = {"model": "m", "split": "dev", "version": "original", **evaluate.compute_metrics(TRUE, PRED)}
    path = evaluate.confusion_matrix_figure(result, tmp_path / "figures" / "c.png")
    assert path.read_bytes().startswith(b"\x89PNG")


def test_evaluate_all_is_tidy_and_repeatable(repo: Path, models: Path, tmp_path: Path) -> None:
    """Return nothing; two runs write the same CSV and leave unrequested splits alone."""
    first = evaluate.evaluate_all(models, tmp_path / "a", ("train", "dev"), repo).read_bytes()
    target = evaluate.evaluate_all(models, tmp_path / "b", ("train", "dev"), repo)
    assert first == target.read_bytes()
    frame = pd.read_csv(target)
    assert list(frame.columns) == evaluate.COLUMNS
    assert set(frame["split"]) == {"train", "dev"}
    assert set(frame["experiment"]) == {"E1", "E2", "E2|E1"}
    assert not frame.duplicated(["model", "split", "version", "metric"]).any()


def test_model_directory_is_loaded(tmp_path: Path) -> None:
    """Return nothing; a tiny random DistilBERT saved to disk gives one label per text."""
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizer

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "film"]
    vocab = {word: i for i, word in enumerate(words)}
    directory = tmp_path / "distilbert"
    DistilBertTokenizer(vocab=vocab, model_max_length=16).save_pretrained(directory)
    settings = DistilBertConfig(
        vocab_size=len(words), dim=8, n_layers=1, n_heads=2, hidden_dim=16, max_position_embeddings=16
    )
    DistilBertForSequenceClassification(settings).save_pretrained(directory)
    assert evaluate.find_models(tmp_path) == [directory]
    predict, _ = evaluate.load_predictor(directory)
    labels = predict(["good film", "bad " * 40, ""])
    assert len(labels) == 3 and set(labels) <= {0, 1}


@pytest.fixture
def seeded_models(repo: Path, tmp_path: Path) -> Path:
    """Return a directory holding both linear pipelines at every seed in SEEDS."""
    for seed in config.SEEDS:
        for variant in train_linear.VARIANTS:
            train_linear.train_variant(variant, repo, tmp_path / "models", tmp_path / "train_results", seed)
    return tmp_path / "models"


def test_split_name_follows_the_naming_rule() -> None:
    """Return nothing; suffixes give the seed, the main seed has none, anything else is refused."""
    assert evaluate.split_name("distilbert_seed21") == ("distilbert", 21)
    assert evaluate.split_name("linear_bigram") == ("linear_bigram", config.SEED)
    for bad in (f"distilbert_seed{config.SEED}", "distilbert_seed7"):
        with pytest.raises(ValueError):
            evaluate.split_name(bad)


def test_name_and_stored_seed_must_agree(models: Path, repo: Path, tmp_path: Path) -> None:
    """Return nothing; a seed-13 pipeline saved under a _seed21 name is refused."""
    shutil.copy(models / "linear_bigram.joblib", models / "linear_bigram_seed21.joblib")
    with pytest.raises(ValueError, match="seed"):
        evaluate.evaluate_all(models, tmp_path / "out", ("dev",), repo)


def test_pairs_stay_within_one_seed(seeded_models: Path, repo: Path, tmp_path: Path) -> None:
    """Return nothing; one E2|E1 comparison per seed, base names in the model column."""
    frame = pd.read_csv(evaluate.evaluate_all(seeded_models, tmp_path / "out", ("dev",), repo))
    assert set(frame["model"]) == {"linear_unigram", "linear_bigram", "linear_bigram|linear_unigram"}
    pairs = frame[frame["metric"] == "mcnemar_n"]
    assert sorted(pairs["seed"].astype(int)) == sorted(list(config.SEEDS) * len(data.VERSIONS))
    assert not frame.duplicated(["model", "seed", "split", "version", "metric"]).any()
    summary = pd.read_csv(tmp_path / "out" / "metrics_summary.csv")
    assert list(summary.columns) == evaluate.SUMMARY_COLUMNS
    assert (summary["n_seeds"] == len(config.SEEDS)).all()


def test_summary_values_and_exclusions() -> None:
    """Return nothing; mean and ddof=1 std are right; pairs, counts and incomplete models are left out."""
    rows = []
    for seed, value in zip(config.SEEDS, (0.7, 0.8, 0.9)):
        rows.append(("E3", "distilbert", "test", "original", seed, "accuracy", value))
        rows.append(("E3", "distilbert", "test", "original", seed, "n", 488))
        rows.append(("E3|E2", "distilbert|linear_bigram", "test", "original", seed, "mcnemar_p_value", 0.5))
    rows.append(("E1", "linear_unigram", "test", "original", config.SEED, "accuracy", 0.8))
    summary = evaluate.summarise(pd.DataFrame(rows, columns=evaluate.COLUMNS))
    assert len(summary) == 1
    row = summary.iloc[0]
    assert (row["model"], row["metric"], row["n_seeds"]) == ("distilbert", "accuracy", 3)
    assert row["mean"] == pytest.approx(0.8) and row["std_sample"] == pytest.approx(0.1)


def test_four_classes_give_a_four_by_four_matrix(tmp_path: Path) -> None:
    """Return nothing; per-class scores, matrix, figure and CSV names use the four AG News labels."""
    labels = config.DATASETS["ag_news"].labels
    result = evaluate.compute_metrics([0, 1, 2, 3, 3], [0, 1, 2, 3, 0], labels)
    assert [len(row) for row in result["confusion_matrix"]] == [4] * 4
    assert list(result["per_class"]) == list(labels.values())
    assert result["accuracy"] == pytest.approx(0.8)
    values = evaluate.metric_values(result, labels)
    assert values["confusion_true_sci_tech_predicted_world"] == 1
    path = evaluate.confusion_matrix_figure(
        {"model": "m", "split": "dev", "version": "original", **result}, tmp_path / "c.png", labels
    )
    assert path.read_bytes().startswith(b"\x89PNG")


def test_majority_baseline_uses_the_training_class() -> None:
    """Return nothing; the class comes from the training labels, not from the labels being scored."""
    baseline = evaluate.majority_baseline([1, 1, 0], [0, 0, 0, 1])
    assert baseline["majority_class"] == 1 and baseline["accuracy"] == pytest.approx(0.25)
