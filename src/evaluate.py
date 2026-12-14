"""The only place metrics are computed: scores, intervals, confusion matrices and McNemar.

--dataset picks the data, labels and models from config.DATASETS. Sentiment writes metrics.csv;
another dataset writes metrics_<dataset>.csv with a majority-class baseline beside every score.
"""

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
DATASET_EXPERIMENTS = {"sentiment": EXPERIMENTS, "ag_news": {"distilbert": "F3"}}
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


def smoke_dir(dataset: str) -> Path:
    """Return where a --limit run reads and writes, two levels down so no real run finds it."""
    return config.MODELS_DIR / "smoke" / dataset


def find_models(models_dir: Path = config.MODELS_DIR) -> list[Path]:
    """Return the saved pipelines and model directories, sorted by name."""
    pipelines = list(models_dir.glob("*.joblib"))
    directories = [p.parent for p in models_dir.glob("*/config.json")]
    return sorted(pipelines + directories, key=model_name)


def load_predictor(
    model_path: Path, device: str | None = None, batch_size: int = BATCH_SIZE
) -> tuple[Predictor, int]:
    """Return (a texts-to-labels function, the seed the model was trained with)."""
    model_path = Path(model_path)
    if model_path.is_dir():
        return _load_transformer(model_path, device, batch_size)
    pipeline = joblib.load(model_path)
    seed = pipeline.named_steps["clf"].random_state
    return lambda texts: [int(label) for label in pipeline.predict(list(texts))], seed


def _load_transformer(model_dir: Path, device: str | None, batch_size: int) -> tuple[Predictor, int]:
    """Return the predictor and seed of a save_pretrained sequence classifier."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    max_length = min(tokenizer.model_max_length, model.config.max_position_embeddings)

    def predict(texts: Sequence[str]) -> list[int]:
        labels: list[int] = []
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                list(texts[start : start + batch_size]),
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


def compute_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], label_map: dict[int, str] | None = None
) -> dict:
    """Return n, accuracy with its interval, macro-F1, per-class scores and the confusion matrix."""
    label_map = label_map or config.LABELS
    ids = sorted(label_map)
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
            label_map[i]: {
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


def majority_baseline(
    train_labels: Sequence[int], y_true: Sequence[int], label_map: dict[int, str] | None = None
) -> dict:
    """Return the metrics of always predicting the commonest training class (lowest id on a tie)."""
    majority = max(sorted(set(train_labels)), key=list(train_labels).count)
    return {"majority_class": majority, **compute_metrics(y_true, [majority] * len(y_true), label_map)}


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


def confusion_matrix_figure(result: dict, path: Path, label_map: dict[int, str] | None = None) -> Path:
    """Return the path of a labelled NxN PNG of one evaluate() result, N being the number of classes."""
    label_map = label_map or config.LABELS
    matrix = result["confusion_matrix"]
    names = [label_map[i] for i in sorted(label_map)]
    size = max(4, len(names) + 1)
    figure = Figure(figsize=(size, size))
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


def metric_values(result: dict, label_map: dict[int, str] | None = None) -> dict[str, float]:
    """Return one evaluate() result flattened to metric name and value."""
    label_map = label_map or config.LABELS
    values = {key: result[key] for key in ("n", "accuracy", "macro_f1")}
    values["accuracy_ci95_low"], values["accuracy_ci95_high"] = result["accuracy_ci95"]
    for name, scores in result["per_class"].items():
        values.update({f"{key}_{name}": value for key, value in scores.items()})
    for i, row in zip(sorted(label_map), result["confusion_matrix"]):
        for j, count in zip(sorted(label_map), row):
            values[f"confusion_true_{label_map[i]}_predicted_{label_map[j]}"] = count
    return values


def _rows(experiment: str, model: str, split: str, version: str, seed: int, values: dict) -> list[dict]:
    """Return one tidy row per metric."""
    return [
        dict(zip(COLUMNS, (experiment, model, split, version, seed, metric, value)))
        for metric, value in values.items()
    ]


def _load_part(dataset: str, split: str, version: str, repo_dir: Path, limit: int | None) -> tuple[list, list]:
    """Return (texts, labels) of one part of a dataset, cut to its first `limit` documents if given."""
    if dataset == "sentiment":
        texts, labels, _ = data.load_split(split, version, repo_dir)
    else:
        texts, labels, _ = data.load_dataset_split(dataset, split, version)
    return texts[:limit], labels[:limit]


def _evaluate_part(
    predictors: dict[str, tuple[Predictor, int]], split: str, version: str, results_dir: Path, repo_dir: Path,
    dataset: str = "sentiment", limit: int | None = None, train_labels: Sequence[int] | None = None,
) -> list[dict]:
    """Return the rows for every model, and every pair of models, on one split and version."""
    label_map = config.dataset_config(dataset).labels
    experiments = DATASET_EXPERIMENTS[dataset]
    tag = "" if dataset == "sentiment" else f"{dataset}_"
    texts, labels = _load_part(dataset, split, version, repo_dir, limit)
    baseline = {}
    if train_labels is not None:
        scores = metric_values(majority_baseline(train_labels, labels, label_map), label_map)
        baseline = {metric: value for metric, value in scores.items() if not NOT_SUMMARISED.match(metric)}
    predictions = {name: predict(texts) for name, (predict, _) in predictors.items()}
    rows: list[dict] = []
    for name, (_, seed) in predictors.items():
        base = split_name(name)[0]
        scores = compute_metrics(labels, predictions[name], label_map)
        result = {"model": name, "split": split, "version": version, **scores}
        added = _rows(experiments[base], base, split, version, seed, metric_values(result, label_map))
        if train_labels is not None:
            added = [{**row, "baseline": baseline.get(row["metric"])} for row in added]
        rows += added
        figure = results_dir / "figures" / f"confusion_{tag}{name}_{split}_{version}.png"
        confusion_matrix_figure(result, figure, label_map)
    for a, b in itertools.combinations(predictors, 2):
        if predictors[a][1] != predictors[b][1]:
            continue  # models are compared only within one seed
        outcome = compare_predictions(labels, predictions[a], predictions[b])
        del outcome["test"]
        base_a, base_b = split_name(a)[0], split_name(b)[0]
        rows += _rows(
            f"{experiments[base_a]}|{experiments[base_b]}", f"{base_a}|{base_b}", split, version,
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
    models_dir: Path | None = None,
    results_dir: Path | None = None,
    splits: Sequence[str] = data.SPLITS,
    repo_dir: Path = data.REPO_DIR,
    dataset: str = "sentiment",
    limit: int | None = None,
    device: str | None = None,
    batch_size: int = BATCH_SIZE,
) -> Path:
    """Return the path of the metrics CSV covering every saved model of a dataset on the chosen splits."""
    entry = config.dataset_config(dataset)
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be at least 1, not {limit}")
    # a --limit run is a smoke test: by default it must not overwrite a real result
    models_dir = models_dir or (smoke_dir(dataset) if limit else entry.models_dir)
    results_dir = results_dir or (smoke_dir(dataset) / "results" if limit else config.RESULTS_DIR)
    paths = find_models(models_dir)
    if not paths:
        raise FileNotFoundError(f"no saved models in {models_dir}")
    experiments = DATASET_EXPERIMENTS[dataset]
    unknown = [model_name(p) for p in paths if split_name(model_name(p))[0] not in experiments]
    if unknown:
        raise ValueError(f"no experiment id for saved models: {unknown}")
    predictors = {model_name(p): load_predictor(p, device, batch_size) for p in paths}
    for name, (_, seed) in predictors.items():
        if split_name(name)[1] != seed:
            raise ValueError(f"{name} was saved with seed {seed}, which its name does not say")
    versions = list(data.VERSIONS) if dataset == "sentiment" else ["original"]
    run = {
        "seeds": sorted({seed for _, seed in predictors.values()}),
        "models": list(predictors),
        "splits": list(splits),
        "versions": versions,
        "confidence_interval": "95% normal approximation",
        "mcnemar_exact_below": EXACT_BELOW,
        "mcnemar_pairs": "same seed only",
        "summary": f"mean and sample std (ddof=1) over seeds {list(config.SEEDS)}, models trained at all of them",
    }
    train_labels = None
    if dataset != "sentiment":
        run["dataset"] = dataset
        run["baseline"] = "always the commonest class of the training labels"
        train_labels = _load_part(dataset, "train", "original", repo_dir, limit)[1]
    if limit:
        run["limit"] = limit
    print("config:", run)
    rows: list[dict] = []
    for split, version in itertools.product(splits, versions):
        rows += _evaluate_part(predictors, split, version, results_dir, repo_dir, dataset, limit, train_labels)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if dataset == "sentiment" else f"_{dataset}"
    target = results_dir / f"metrics{tag}.csv"
    columns = COLUMNS if train_labels is None else COLUMNS + ["baseline"]
    metrics = pd.DataFrame(rows, columns=columns)
    metrics.to_csv(target, index=False, lineterminator="\n")
    summary = summarise(metrics)
    if dataset == "sentiment" or len(summary):  # AG News has one seed, so no spread to report
        summary.to_csv(results_dir / f"metrics_summary{tag}.csv", index=False, lineterminator="\n")
    data.write_json(run, results_dir / f"evaluate_run_log{tag}.json")
    return target


def main() -> None:
    """Return nothing; run the --all command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", required=True, help="evaluate every saved model")
    parser.add_argument(
        "--splits", nargs="+", choices=data.SPLITS, default=list(data.SPLITS),
        help="splits to evaluate; the default includes the test split",
    )
    parser.add_argument("--dataset", choices=tuple(config.DATASETS), default="sentiment")
    parser.add_argument("--limit", type=int, help="smoke test on the first N documents of models/smoke/")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="default: cuda when torch sees a GPU")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    config.set_seeds()
    written = evaluate_all(
        splits=args.splits, dataset=args.dataset, limit=args.limit, device=args.device, batch_size=args.batch_size
    )
    print("written:", written)


if __name__ == "__main__":
    main()
