"""Shared seed, label map and paths, imported by everything else in the project."""

import os
import random
from dataclasses import dataclass
from pathlib import Path

SEED: int = 13  # the main seed: every single-seed experiment uses it
SEEDS: tuple[int, ...] = (13, 21, 42)  # E5 repeats E2 and E3 with each
ROOT: Path = Path(__file__).resolve().parents[1]


def _root_override(variable: str, default: Path) -> Path:
    """Return the directory named by an environment variable, or default when it is unset or empty."""
    value = os.environ.get(variable)
    return Path(value).resolve() if value else default


# FL_DATA_DIR and FL_MODELS_DIR let parallel git worktrees share one copy of the data and models
DATA_DIR: Path = _root_override("FL_DATA_DIR", ROOT / "data")
RAW_DATA_DIR: Path = DATA_DIR / "raw"
MODELS_DIR: Path = _root_override("FL_MODELS_DIR", ROOT / "models")
RESULTS_DIR: Path = ROOT / "results"
DEMO_JSON: Path = ROOT / "web" / "public" / "data" / "demo.json"


@dataclass(frozen=True)
class DatasetConfig:
    """One dataset: its label map and where its raw files and saved models live."""

    labels: dict[int, str]
    data_dir: Path
    models_dir: Path  # every saved model of this dataset
    transformer_name: str = "distilbert"  # directory of the fine-tuned model at SEED, inside models_dir


# AG News models sit one level down, so the sentiment-only glob models/*/config.json never finds them
DATASETS: dict[str, DatasetConfig] = {
    "sentiment": DatasetConfig(
        labels={0: "negative", 1: "positive"},
        data_dir=RAW_DATA_DIR / "counterfactually-augmented-data",
        models_dir=MODELS_DIR,
    ),
    "ag_news": DatasetConfig(
        labels={0: "world", 1: "sports", 2: "business", 3: "sci_tech"},
        data_dir=RAW_DATA_DIR / "ag_news",
        models_dir=MODELS_DIR / "ag_news",
    ),
}
LABELS: dict[int, str] = DATASETS["sentiment"].labels  # phase 1 name for the sentiment label map


def dataset_config(dataset: str) -> DatasetConfig:
    """Return the registry entry of a dataset, or raise if the name is unknown."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {tuple(DATASETS)}")
    return DATASETS[dataset]


def display_path(path: Path) -> str:
    """Return path as written in run logs: relative to the repository, also for an overridden root.

    A file under FL_MODELS_DIR or FL_DATA_DIR is logged as models/... or data/..., so a worktree
    writes the same log as the main checkout and no machine path is committed.
    """
    for root, prefix in ((MODELS_DIR, "models"), (DATA_DIR, "data")):
        if path.is_relative_to(root):
            return (Path(prefix) / path.relative_to(root)).as_posix()
    return path.relative_to(ROOT).as_posix()


def load_model_dir(model_dir: Path, device: str = "cpu"):
    """Return (model in eval mode on device, fast tokeniser) from a save_pretrained directory."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if not tokenizer.is_fast:
        raise ValueError("a fast tokeniser is needed for the offset mapping")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    return model, tokenizer


def check_seed(seed: int) -> int:
    """Return seed unchanged, or raise if it is not one of SEEDS."""
    if seed not in SEEDS:
        raise ValueError(f"seed {seed} is not in config.SEEDS {SEEDS}")
    return seed


def seed_suffix(seed: int) -> str:
    """Return the model-name suffix for a seed: empty for SEED, else '_seed<n>'."""
    return "" if check_seed(seed) == SEED else f"_seed{seed}"


def set_seeds(seed: int = SEED) -> None:
    """Return nothing; seed random, numpy and torch with seed, which must be in SEEDS."""
    import numpy as np
    import torch

    check_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_transformer(dataset: str, seed: int = SEED, device: str = "cpu"):
    """Return (model, tokeniser) of a dataset's fine-tuned DistilBERT, checked against its label map."""
    entry = dataset_config(dataset)
    model_dir = entry.models_dir / (entry.transformer_name + seed_suffix(seed))
    if not model_dir.is_dir():
        raise FileNotFoundError(f"no saved {dataset} model at {model_dir}")
    model, tokenizer = load_model_dir(model_dir, device)
    if model.config.num_labels != len(entry.labels):
        raise ValueError(f"{model_dir} has {model.config.num_labels} classes, {dataset} has {len(entry.labels)}")
    return model, tokenizer
