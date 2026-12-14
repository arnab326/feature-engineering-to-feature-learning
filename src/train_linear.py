"""E1 and E2: TF-IDF and logistic regression, with C chosen on the validation split."""

import argparse
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config, data, evaluate

VARIANTS = {"unigram": (1, 1), "bigram": (1, 2)}
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
MAX_ITER = 2000
SELECTION_METRIC = "macro_f1"
MIN_VALIDATION_ACCURACY = 0.55  # at or below this the labels or data are likely wrong


def build_pipeline(ngram_range: tuple[int, int], c: float, seed: int = config.SEED) -> Pipeline:
    """Return an unfitted TF-IDF and logistic regression pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=ngram_range)),
            ("clf", LogisticRegression(C=c, max_iter=MAX_ITER, random_state=seed)),
        ]
    )


def select_c(
    ngram_range: tuple[int, int], train: data.Split, dev: data.Split, seed: int = config.SEED
) -> tuple[Pipeline, float, dict]:
    """Return (fitted pipeline, C, validation metrics per C); ties go to the smaller C."""
    best, scores = None, {}
    for c in sorted(C_GRID):
        pipeline = build_pipeline(ngram_range, c, seed).fit(train[0], train[1])
        scores[c] = evaluate.compute_metrics(dev[1], pipeline.predict(dev[0]))
        if best is None or scores[c][SELECTION_METRIC] > scores[best[1]][SELECTION_METRIC]:
            best = (pipeline, c)
    return best[0], best[1], scores


def train_variant(
    variant: str,
    repo_dir: Path = data.REPO_DIR,
    models_dir: Path = config.MODELS_DIR,
    results_dir: Path = config.RESULTS_DIR,
    seed: int = config.SEED,
) -> dict:
    """Return the report of one trained variant, after saving its pipeline and metrics."""
    start = time.perf_counter()
    ngram_range = VARIANTS[variant]
    # only these two parts are ever loaded here: no test set is touched
    train = data.load_split("train", "original", repo_dir)
    dev = data.load_split("dev", "original", repo_dir)
    base = f"linear_{variant}"
    name = base + config.seed_suffix(seed)
    run = {
        "experiment": evaluate.EXPERIMENTS[base],
        "model": name,
        "seed": seed,
        "ngram_range": list(ngram_range),
        "c_grid": list(C_GRID),
        "max_iter": MAX_ITER,
        "selection": f"validation {SELECTION_METRIC}",
        "train_data": "train/original",
        "validation_data": "dev/original",
        "split_sizes": {"train": len(train[0]), "validation": len(dev[0])},
    }
    print("config:", run)
    pipeline, c, scores = select_c(ngram_range, train, dev, seed)
    if scores[c]["accuracy"] <= MIN_VALIDATION_ACCURACY:
        raise RuntimeError(f"{name}: validation accuracy {scores[c]['accuracy']}: check labels and data")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, models_dir / f"{name}.joblib")
    report = {
        "config": {**run, "selected_c": c, "c_at_grid_edge": c in (min(C_GRID), max(C_GRID))},
        "train": evaluate.compute_metrics(train[1], pipeline.predict(train[0])),
        "validation": scores[c],
        "c_search": {str(value): score[SELECTION_METRIC] for value, score in scores.items()},
        "vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
        "runtime_seconds": time.perf_counter() - start,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    data.write_json(report, results_dir / f"metrics_{name}.json")
    return report


def main() -> None:
    """Return nothing; train the chosen variants at one seed and write the run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=config.SEED, choices=config.SEEDS)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = parser.parse_args()
    config.set_seeds(args.seed)
    runs = {}
    for variant in args.variants:
        report = train_variant(variant, seed=args.seed)
        if report["config"]["c_at_grid_edge"]:
            print(f"warning: selected C={report['config']['selected_c']} is at the edge of the grid")
        print(
            f"selected C={report['config']['selected_c']}; "
            f"train accuracy {report['train']['accuracy']:.4f}; "
            f"validation accuracy {report['validation']['accuracy']:.4f}, "
            f"macro-F1 {report['validation']['macro_f1']:.4f}; "
            f"vocabulary {report['vocabulary_size']}; {report['runtime_seconds']:.1f}s"
        )
        runs[variant] = {**report["config"], "runtime_seconds": report["runtime_seconds"]}
    data.write_json(runs, f"train_linear_run_log{config.seed_suffix(args.seed)}.json")


if __name__ == "__main__":
    main()
