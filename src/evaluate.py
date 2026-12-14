"""The only place metrics are computed: scores, intervals, confusion matrices and McNemar."""

import argparse
import itertools
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import joblib
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from statsmodels.stats.contingency_tables import mcnemar as mcnemar_test

from src import config, data

EXPERIMENTS = {"linear_unigram": "E1", "linear_bigram": "E2", "distilbert": "E3"}
Z_95 = 1.959963984540054
EXACT_BELOW = 25  # discordant pairs below which McNemar uses the exact binomial test
BATCH_SIZE = 32
SEED_NAME = re.compile(r"^(?P<base>.+)_seed(?P<seed>\d+)$")
SUMMARY_COLUMNS = ["experiment", "model", "split", "version", "metric", "n_seeds", "seeds", "mean", "std_sample"]
NOT_SUMMARISED = re.compile(r"^(n|accuracy_ci95_.*|support_.*|confusion_.*)$")  # counts and bounds, not scores
COLUMNS = ["experiment", "model", "split", "version", "seed", "metric", "value"]
Predictor = Callable[[Sequence[str]], list[int]]


def model_name(model_path: Path) -> str:
    """Return the model's name: the file stem, or the directory name."""
    return Path(model_path).stem if Path(model_path).suffix == ".joblib" else Path(model_path).name


def split_name(name: str) -> tuple[str, int]:
    """Return (base model name, seed) for a saved model's name; no suffix means config.SEED."""
    match = SEED_NAME.match(name)
    base, seed = (match["base"], int(match["seed"])) if match else (name, config.SEED)
    if name != base + config.seed_suffix(seed):  # also refuses seeds outside SEEDS
        raise ValueError(f"model name {name!r} does not follow the seed naming rule")
    return base, seed


def find_models(models_dir: Path = config.MODELS_DIR) -> list[Path]:
    """Return the saved pipelines and model directories, sorted by name."""
    pipelines = list(models_dir.glob("*.joblib"))
    directories = [p.parent for p in models_dir.glob("*/config.json")]
    return sorted(pipelines + directories, key=model_name)


def load_predictor(model_path: Path) -> tuple[Predictor, int]:
    """Return (a texts-to-labels function, the seed the model was trained with)."""
    model_path = Path(model_path)
    if model_path.is_dir():
        return _load_transformer(model_path)
    pipeline = joblib.load(model_path)
    seed = pipeline.named_steps["clf"].random_state
    return lambda texts: [int(label) for label in pipeline.predict(list(texts))], seed


def _load_transformer(model_dir: Path) -> tuple[Predictor, int]:
    """Return the predictor and seed of a save_pretrained sequence classifier."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    max_length = min(tokenizer.model_max_length, model.config.max_position_embeddings)

    def predict(texts: Sequence[str]) -> list[int]:
        labels: list[int] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(
                list(texts[start : start + BATCH_SIZE]),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                labels.extend(model(**batch).logits.argmax(dim=-1).tolist())
        return labels

    return predict, getattr(model.config, "seed", config.SEED)


def confidence_interval(accuracy: float, n: int) -> tuple[float, float]:
    """Return the 95% normal-approximation interval for an accuracy, clipped to [0, 1]."""
    half = Z_95 * math.sqrt(accuracy * (1 - accuracy) / n)
    return max(0.0, accuracy - half), min(1.0, accuracy + half)


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Return n, accuracy with its interval, macro-F1, per-class scores and the confusion matrix."""
    ids = sorted(config.LABELS)
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, zero_division=0
    )
    return {
        "n": len(y_true),
        "accuracy": accuracy,
        "accuracy_ci95": list(confidence_interval(accuracy, len(y_true))),
        "macro_f1": float(f1.mean()),
        "per_class": {
            config.LABELS[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in ids
        },
        # rows are the true label, columns the predicted label, both in label-id order
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


def evaluate(model_path: Path, split: str, version: str, repo_dir: Path = data.REPO_DIR) -> dict:
    """Return the metrics of one saved model on one split and version."""
    texts, labels, _ = data.load_split(split, version, repo_dir)
    predict, seed = load_predictor(model_path)
    return {
        "model": model_name(model_path),
        "split": split,
        "version": version,
        "seed": seed,
        **compute_metrics(labels, predict(texts)),
    }


def confusion_matrix_figure(result: dict, path: Path) -> Path:
    """Return the path of a labelled 2x2 PNG of one evaluate() result."""
    matrix = result["confusion_matrix"]
    names = [config.LABELS[i] for i in sorted(config.LABELS)]
    figure = Figure(figsize=(4, 4))
    axis = figure.subplots()
    axis.imshow(matrix, cmap="Blues", vmin=0)
    largest = max(max(row) for row in matrix)
    for row, col in itertools.product(range(len(names)), repeat=2):
        colour = "white" if matrix[row][col] > largest / 2 else "black"
        axis.text(col, row, str(matrix[row][col]), ha="center", va="center", color=colour)
    axis.set_xticks(range(len(names)), names)
    axis.set_yticks(range(len(names)), names)
    axis.set_xlabel("predicted label")
    axis.set_ylabel("true label")
    axis.set_title(f"{result['model']}: {result['split']} ({result['version']}), n={result['n']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return path


def compare_predictions(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int]) -> dict:
    """Return McNemar's contingency counts and p-value for two sets of predictions."""
    table = [[0, 0], [0, 0]]  # indexed [a is wrong][b is wrong]
    for true, a, b in zip(y_true, pred_a, pred_b, strict=True):
        table[a != true][b != true] += 1
    only_a, only_b = table[0][1], table[1][0]
    exact = only_a + only_b < EXACT_BELOW
    p_value = mcnemar_test(table, exact=exact, correction=True).pvalue if only_a + only_b else 1.0
    return {
        "n": len(y_true),
        "both_correct": table[0][0],
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "both_wrong": table[1][1],
        "p_value": float(p_value),
        "test": "exact binomial" if exact else "chi-square with continuity correction",
    }


def mcnemar(model_a: Path, model_b: Path, split: str, version: str, repo_dir: Path = data.REPO_DIR) -> dict:
    """Return McNemar's test between two saved models on one split and version."""
    texts, labels, _ = data.load_split(split, version, repo_dir)
    predict_a, _ = load_predictor(model_a)
    predict_b, _ = load_predictor(model_b)
    return compare_predictions(labels, predict_a(texts), predict_b(texts))


def metric_values(result: dict) -> dict[str, float]:
    """Return one evaluate() result flattened to metric name and value."""
    values = {key: result[key] for key in ("n", "accuracy", "macro_f1")}
    values["accuracy_ci95_low"], values["accuracy_ci95_high"] = result["accuracy_ci95"]
    for name, scores in result["per_class"].items():
        values.update({f"{key}_{name}": value for key, value in scores.items()})
    for i, row in zip(sorted(config.LABELS), result["confusion_matrix"]):
        for j, count in zip(sorted(config.LABELS), row):
            values[f"confusion_true_{config.LABELS[i]}_predicted_{config.LABELS[j]}"] = count
    return values


def _rows(experiment: str, model: str, split: str, version: str, seed: int, values: dict) -> list[dict]:
    """Return one tidy row per metric."""
    return [
        dict(zip(COLUMNS, (experiment, model, split, version, seed, metric, value)))
        for metric, value in values.items()
    ]


def _evaluate_part(
    predictors: dict[str, tuple[Predictor, int]], split: str, version: str, results_dir: Path, repo_dir: Path
) -> list[dict]:
    """Return the rows for every model, and every pair of models, on one split and version."""
    texts, labels, _ = data.load_split(split, version, repo_dir)
    predictions = {name: predict(texts) for name, (predict, _) in predictors.items()}
    rows: list[dict] = []
    for name, (_, seed) in predictors.items():
        base = split_name(name)[0]
        result = {"model": name, "split": split, "version": version, **compute_metrics(labels, predictions[name])}
        rows += _rows(EXPERIMENTS[base], base, split, version, seed, metric_values(result))
        confusion_matrix_figure(result, results_dir / "figures" / f"confusion_{name}_{split}_{version}.png")
    for a, b in itertools.combinations(predictors, 2):
        if predictors[a][1] != predictors[b][1]:
            continue  # models are compared only within one seed
        outcome = compare_predictions(labels, predictions[a], predictions[b])
        del outcome["test"]
        base_a, base_b = split_name(a)[0], split_name(b)[0]
        rows += _rows(
            f"{EXPERIMENTS[base_a]}|{EXPERIMENTS[base_b]}", f"{base_a}|{base_b}", split, version,
            predictors[a][1], {f"mcnemar_{key}": value for key, value in outcome.items()},
        )
    return rows


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return mean and sample standard deviation over SEEDS for every model trained at all of them."""
    scores = metrics[~metrics["model"].str.contains("|", regex=False)]
    scores = scores[~scores["metric"].str.match(NOT_SUMMARISED)]
    seeds = scores.groupby("model")["seed"].agg(lambda s: set(s.astype(int)))
    complete = [model for model, found in seeds.items() if found == set(config.SEEDS)]
    scores = scores[scores["model"].isin(complete)]
    keys = ["experiment", "model", "split", "version", "metric"]
    summary = scores.groupby(keys, sort=False)["value"].agg(
        n_seeds="count", mean="mean", std_sample=lambda v: v.std(ddof=1)
    ).reset_index()
    summary["seeds"] = " ".join(str(seed) for seed in config.SEEDS)
    return summary[SUMMARY_COLUMNS]


def evaluate_all(
    models_dir: Path = config.MODELS_DIR,
    results_dir: Path = config.RESULTS_DIR,
    splits: Sequence[str] = data.SPLITS,
    repo_dir: Path = data.REPO_DIR,
) -> Path:
    """Return the path of metrics.csv covering every saved model on the chosen splits; also writes metrics_summary.csv."""
    paths = find_models(models_dir)
    if not paths:
        raise FileNotFoundError(f"no saved models in {models_dir}")
    unknown = [model_name(p) for p in paths if split_name(model_name(p))[0] not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"no experiment id for saved models: {unknown}")
    predictors = {model_name(p): load_predictor(p) for p in paths}
    for name, (_, seed) in predictors.items():
        if split_name(name)[1] != seed:
            raise ValueError(f"{name} was saved with seed {seed}, which its name does not say")
    run = {
        "seeds": sorted({seed for _, seed in predictors.values()}),
        "models": list(predictors),
        "splits": list(splits),
        "versions": list(data.VERSIONS),
        "confidence_interval": "95% normal approximation",
        "mcnemar_exact_below": EXACT_BELOW,
        "mcnemar_pairs": "same seed only",
        "summary": f"mean and sample std (ddof=1) over seeds {list(config.SEEDS)}, models trained at all of them",
    }
    print("config:", run)
    rows: list[dict] = []
    for split, version in itertools.product(splits, data.VERSIONS):
        rows += _evaluate_part(predictors, split, version, results_dir, repo_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    target = results_dir / "metrics.csv"
    metrics = pd.DataFrame(rows, columns=COLUMNS)
    metrics.to_csv(target, index=False, lineterminator="\n")
    summarise(metrics).to_csv(results_dir / "metrics_summary.csv", index=False, lineterminator="\n")
    data.write_json(run, results_dir / "evaluate_run_log.json")
    return target


def main() -> None:
    """Return nothing; run the --all command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", required=True, help="evaluate every saved model")
    parser.add_argument(
        "--splits", nargs="+", choices=data.SPLITS, default=list(data.SPLITS),
        help="splits to evaluate; the default includes both test sets",
    )
    args = parser.parse_args()
    config.set_seeds()
    print("written:", evaluate_all(splits=args.splits))


if __name__ == "__main__":
    main()
