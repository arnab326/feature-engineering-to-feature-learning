"""Shared seed, label map and paths, imported by everything else in the project."""

import random
from pathlib import Path

SEED: int = 13  # the main seed: every single-seed experiment uses it
SEEDS: tuple[int, ...] = (13, 21, 42)  # E5 repeats E2 and E3 with each
LABELS: dict[int, str] = {0: "negative", 1: "positive"}

ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
MODELS_DIR: Path = ROOT / "models"
RESULTS_DIR: Path = ROOT / "results"
DEMO_JSON: Path = ROOT / "web" / "public" / "data" / "demo.json"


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
