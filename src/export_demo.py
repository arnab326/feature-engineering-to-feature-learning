"""Build the website's data files in web/public/data/ from results/ only.

One JSON file per part of the site: meta, accuracy, rq4, probing, concepts, audit, examples and
explanations; docs/DATA_CONTRACT.md describes every field. Every number comes from a file under
results/ that a script in this repository wrote, or is computed here from such files (means over
documents, and the majority-class baseline from the class counts); the website types no number by
hand (rule 9). Before reading anything, every required source is checked to exist, and all missing
ones are named in one error. No default is ever substituted. The one exception is the optional
audit (F10): without results/audit.json, audit.json says "not_measured". Concept names are read
from docs/concept_names.json; a concept without one has name null.

git_commit and generated_at are HEAD's hash and commit time, and the export refuses to run while
the working tree has other uncommitted changes, so the hash names the results that were read.
Committing the data files then makes a newer commit; meta.json's source note says so.
"""

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import pandas as pd

from src import config, data
from src.evaluate import majority_baseline
from src.overlap import edit_spans, words

SOURCES = {
    "dataset": "dataset_summary.json",
    "metrics": "metrics_summary.csv",
    "metrics_seeds": "metrics.csv",
    "metrics_ag_news": "metrics_ag_news.csv",
    "train_linear_log": "train_linear_run_log.json",
    "train_log": "train_transformer_run_log.json",
    "train_log_ag_news": "train_transformer_run_log_ag_news.json",
    "rq4_sentiment": "rq4_overlap_sentiment.json",
    "rq4_ag_news": "rq4_overlap_ag_news.json",
    "chi2_sentiment": "chi2_selected_sentiment.json",
    "chi2_ag_news": "chi2_selected_ag_news.json",
    "probing": "probing.csv",
    "probing_log": "probing_run_log.json",
    "concepts": "concepts.json",
    "overlap": "overlap.csv",
    "faithfulness": "faithfulness.csv",
    "documents": "e6_documents.json",
    "linear_bigram": "explanations/e6_linear_bigram.json",
    "distilbert": "explanations/e6_ig_distilbert_pad_steps50.json",
    "invented_word": "explanations/invented_word.json",
}
AUDIT_SOURCE = "audit.json"  # optional: F10
CONCEPT_NAMES = config.ROOT / "docs" / "concept_names.json"  # optional
FILES = ("accuracy", "rq4", "probing", "concepts", "audit", "examples", "explanations")
METHODS = {"linear_bigram": "contribution", "distilbert": "integrated_gradients"}
METRICS = ("accuracy", "macro_f1")
K_LABELS = ("1", "5", "10", "20%")
CARD_RUNS = ("classifsae_lambda1", "topk")  # the runs whose 20 concepts are exported in full
N_PER_LABEL = 3
RUN_LOG = "export_demo_run_log.json"


def check_sources(results_dir: Path) -> dict[str, Path]:
    """Return the source paths by key; raise FileNotFoundError naming every missing one."""
    paths = {key: results_dir / name for key, name in SOURCES.items()}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("demo export sources missing: " + ", ".join(missing))
    return paths


def _records(table: pd.DataFrame) -> list[dict]:
    """Return table rows as dicts, with NaN as None and numpy scalars as Python values."""
    return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
            for row in json.loads(table.to_json(orient="records"))]


def _read_json(path: Path) -> dict:
    """Return the parsed content of one JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def sentiment_baselines(counts: dict) -> dict[str, dict]:
    """Return, per test version, the scores of always predicting the commonest train/original class."""
    def labels(part: dict) -> list[int]:
        """Return one label per document, rebuilt from the class counts."""
        return [label for label, name in config.LABELS.items() for _ in range(part[name])]

    train = labels(counts["train"]["original"])
    return {version: majority_baseline(train, labels(part), config.LABELS) for version, part in counts["test"].items()}


def seed_intervals(table: pd.DataFrame, model: str, version: str) -> list[dict]:
    """Return each seed's 95% interval for one model's test accuracy, in seed order."""
    rows = table[(table["split"] == "test") & (table["model"] == model) & (table["version"] == version)]
    bounds = rows.pivot(index="seed", columns="metric", values="value").sort_index()
    return [{"seed": int(seed), "ci95_low": float(row["accuracy_ci95_low"]), "ci95_high": float(row["accuracy_ci95_high"])}
            for seed, row in bounds.iterrows()]


def sentiment_accuracy(path: Path, dataset_path: Path, seeds_path: Path) -> list[dict]:
    """Return the across-seed mean and sample std of accuracy and macro-F1 on both test sets, with baselines
    and, for accuracy, each seed's interval."""
    table = pd.read_csv(path)
    rows = table[(table["split"] == "test") & table["metric"].isin(METRICS)]
    if rows.empty:
        raise ValueError(f"{path}: no test rows for {METRICS}")
    records = _records(rows[["experiment", "model", "version", "metric", "n_seeds", "seeds", "mean", "std_sample"]])
    baselines = sentiment_baselines(_read_json(dataset_path)["counts"])
    by_seed = pd.read_csv(seeds_path)
    for record in records:
        record["baseline_majority_class"] = baselines[record["version"]][record["metric"]]
        record["seed_intervals"] = (seed_intervals(by_seed, record["model"], record["version"])
                                    if record["metric"] == "accuracy" else [])
    return records


def ag_news_accuracy(path: Path) -> list[dict]:
    """Return AG News test accuracy and macro-F1 with their majority-class baselines and accuracy's interval."""
    table = pd.read_csv(path)
    rows = table[table["split"] == "test"].set_index("metric")
    if not set(METRICS) <= set(rows.index):
        raise ValueError(f"{path}: no test rows for {METRICS}")
    records = []
    for metric in METRICS:
        row = rows.loc[metric]
        record = {"experiment": row["experiment"], "model": row["model"], "version": row["version"],
                  "seed": int(row["seed"]), "metric": metric, "value": float(row["value"]),
                  "baseline_majority_class": float(row["baseline"]), "ci95_low": None, "ci95_high": None,
                  "n_documents": int(rows.loc["n", "value"])}
        if metric == "accuracy":
            record["ci95_low"] = float(rows.loc["accuracy_ci95_low", "value"])
            record["ci95_high"] = float(rows.loc["accuracy_ci95_high", "value"])
        records.append(record)
    return records


def training_runs(paths: dict[str, Path], log_dates: dict[str, str]) -> list[dict]:
    """Return where and when each model was trained, from its run log; null where the log does not say."""
    linear = _read_json(paths["train_linear_log"])
    logs = [("train_linear_log", "sentiment", linear["unigram"]), ("train_linear_log", "sentiment", linear["bigram"]),
            ("train_log", "sentiment", _read_json(paths["train_log"])),
            ("train_log_ag_news", "ag_news", _read_json(paths["train_log_ag_news"]))]
    return [{"experiment": log["experiment"], "dataset": dataset, "model": log["model"], "seed": log["seed"],
             "base_model": log.get("base_model"), "device": log.get("device"),
             "log": f"results/{paths[key].name}", "log_committed_at": log_dates.get(key)}
            for key, dataset, log in logs]


def rq4_section(paths: dict[str, Path]) -> dict:
    """Return, per dataset, the chi-square words and their comparison with the attributions, chance included."""
    datasets = {}
    for dataset in config.DATASETS:
        compared = _read_json(paths[f"rq4_{dataset}"])
        selected = _read_json(paths[f"chi2_{dataset}"])
        datasets[dataset] = {
            **{k: compared[k] for k in ("headline", "entries_used", "min_documents", "ks", "chance",
                                        "validity_check", "methods")},
            "chi2": {k: selected[k] for k in ("statistic", "ranking", "n_documents", "vocabulary_size",
                                              "top_per_class", "terms")},
        }
    return {"datasets": datasets}


def probing_section(path: Path, log_path: Path) -> dict:
    """Return every probe's accuracy with its majority and control baselines, and how it was set up."""
    log = _read_json(log_path)
    setup = ("documents", "probe_split", "variants", "hidden_states", "properties", "thirds", "probe", "baselines")
    return {"setup": {k: log[k] for k in setup}, "rows": _records(pd.read_csv(path))}


def load_concept_names(path: Path) -> dict[str, dict[str, str]]:
    """Return {run: {concept id: name}}, or nothing when the file does not exist."""
    return _read_json(path) if path.is_file() else {}


def concepts_section(path: Path, names: dict[str, dict[str, str]]) -> dict:
    """Return every SAE's RAcc and means, with the concepts of CARD_RUNS in full."""
    content = _read_json(path)
    runs = {run["name"]: run for run in content["saes"]}
    missing = [name for name in CARD_RUNS if name not in runs]
    if missing:
        raise ValueError(f"{path}: no run called {missing}")
    for name, named in names.items():
        known = {str(i) for i in runs[name]["concept_ids"]} if name in CARD_RUNS else set()
        if not set(named) <= known:
            raise ValueError(f"concept names given for concepts that are not exported: {name} {sorted(set(named) - known)}")
    exported = []
    for name, run in runs.items():
        record = {k: run[k] for k in ("name", "main", "settings", "racc", "full_reconstruction_agreement", "summary")}
        record["concepts"] = None
        if name in CARD_RUNS:
            record["concepts"] = [{"name": names.get(name, {}).get(str(c["id"])), **c} for c in run["concepts"]]
        exported.append(record)
    setup = ("dataset", "split", "seed", "n_documents", "encoder", "top_words", "min_word_documents",
             "activation_rule", "concept_sim_source")
    return {**{k: content[k] for k in setup}, "saes": exported}


def audit_section(results_dir: Path) -> dict:
    """Return F10's results, or the statement that it was not measured."""
    path = results_dir / AUDIT_SOURCE
    if not path.is_file():
        return {"status": "not_measured"}
    return {"status": "measured", "results": _read_json(path)}


def overlap_section(path: Path) -> list[dict]:
    """Return mean Edit-Overlap@k and mean chance per model, method and k."""
    table = pd.read_csv(path)
    means = table.groupby(["model", "method", "k"], sort=False).agg(
        overlap=("overlap", "mean"), chance=("chance", "mean"), n_documents=("doc_id", "nunique"))
    return _records(means.reset_index())


def faithfulness_section(path: Path) -> list[dict]:
    """Return mean comprehensiveness and sufficiency per model, method and k label, random baseline included."""
    table = pd.read_csv(path, dtype={"k_label": str})
    if set(table["k_label"]) != set(K_LABELS):
        raise ValueError(f"{path}: k labels {sorted(set(table['k_label']))} are not {K_LABELS}")
    table["k_label"] = pd.Categorical(table["k_label"], categories=K_LABELS, ordered=True)
    means = table.groupby(["model", "method", "k_label"], sort=False, observed=True).agg(
        comprehensiveness=("comprehensiveness", "mean"), sufficiency=("sufficiency", "mean"), n_documents=("doc_id", "nunique"))
    return _records(means.reset_index().astype({"k_label": str}))


def choose_examples(documents: list[dict], n_per_label: int = N_PER_LABEL, seed: int = config.SEED) -> list[int]:
    """Return n_per_label ids per true label drawn with random.Random(seed), labels in order, each pool sorted."""
    rng = random.Random(seed)
    chosen = []
    for label in sorted(config.LABELS):
        pool = sorted(d["id"] for d in documents if d["label"] == label)
        if len(pool) < n_per_label:
            raise ValueError(f"only {len(pool)} documents with label {label}")
        chosen += sorted(rng.sample(pool, n_per_label))
    return chosen


def _version(document: dict, version: str, label_key: str, entries: dict[str, dict]) -> dict:
    """Return one version of an example: text, true label, words, and each model's prediction and scores."""
    tokens = words(document[version])
    models = {}
    for model, entry in entries.items():
        if entry["tokens"] != tokens:
            raise ValueError(f"id {document['id']} {version}: {model} words differ from the text")
        models[model] = {"method": METHODS[model], "predicted": config.LABELS[entry["predicted"]],
                         "confidence": entry["proba"], "scores": entry["scores"]}
    return {"text": document[version], "label": config.LABELS[document[label_key]], "tokens": tokens, "models": models}


def examples_section(paths: dict[str, Path]) -> list[dict]:
    """Return the six examples: both versions, both models' explanations and the human edit spans."""
    documents = {d["id"]: d for d in data.load_selection(paths["documents"])}
    entries = {
        model: {(e["id"], e["version"]): e for e in json.loads(paths[model].read_text(encoding="utf-8"))["documents"]}
        for model in METHODS
    }
    examples = []
    for doc_id in choose_examples(list(documents.values())):
        d = documents[doc_id]
        versions = {version: _version(d, version, key, {m: entries[m][(doc_id, version)] for m in METHODS})
                    for version, key in (("original", "label"), ("revised", "revised_label"))}
        spans = edit_spans(versions["original"]["tokens"], versions["revised"]["tokens"])
        examples.append({"id": doc_id, "edit_spans": spans, **versions})
    return examples


def invented_word_section(path: Path) -> dict:
    """Return the invented-word example without the explanation internals."""
    source = json.loads(path.read_text(encoding="utf-8"))
    models = {model: {"method": METHODS[model], "predicted": config.LABELS[e["predicted"]], "confidence": e["proba"],
                      "tokens": e["tokens"], "scores": e["scores"]}
              for model, e in source["explanations"].items()}
    keys = ("text", "word", "word_positions", "tfidf_features_containing_word", "distilbert_subwords")
    return {**{k: source[k] for k in keys}, "models": models}


def build_files(results_dir: Path, commit: str, committed_at: str,
                concept_names: Path = CONCEPT_NAMES,
                log_dates: dict[str, str] | None = None) -> dict[str, dict]:
    """Return {file name without .json: content} built from results_dir, meta stamped with the given commit."""
    paths = check_sources(results_dir)
    summary = _read_json(paths["dataset"])
    ag_news = summary.pop("ag_news")
    sections = {
        "accuracy": {"sentiment": sentiment_accuracy(paths["metrics"], paths["dataset"], paths["metrics_seeds"]),
                     "ag_news": ag_news_accuracy(paths["metrics_ag_news"])},
        "rq4": rq4_section(paths),
        "probing": probing_section(paths["probing"], paths["probing_log"]),
        "concepts": concepts_section(paths["concepts"], load_concept_names(concept_names)),
        "audit": audit_section(results_dir),
        "examples": {"examples": examples_section(paths),
                     "invented_word": invented_word_section(paths["invented_word"])},
        "explanations": {"edit_overlap": overlap_section(paths["overlap"]),
                         "faithfulness": faithfulness_section(paths["faithfulness"])},
    }
    files = {name: {"status": "measured", **content} for name, content in sections.items()}
    files["meta"] = {
        "status": "measured",
        "source": f"generated by python -m src.export_demo from results/ at commit {commit}; "
                  "the commit that adds these files is newer",
        "generated_at": committed_at,
        "git_commit": commit,
        "seed": config.SEED,
        "labels": {name: {str(k): v for k, v in entry.labels.items()} for name, entry in config.DATASETS.items()},
        "datasets": {"sentiment": summary, "ag_news": ag_news},
        "runs": training_runs(paths, log_dates or {}),
        "files": {name: files[name]["status"] for name in FILES},
    }
    return files


def write_files(files: dict[str, dict], directory: Path) -> list[Path]:
    """Return the paths after writing each content as <name>.json; NaN or infinity raises before any write."""
    texts = {name: json.dumps(content, indent=2, allow_nan=False) + "\n" for name, content in files.items()}
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in texts.items():
        path = directory / f"{name}.json"
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def _git(*args: str) -> str:
    """Return the output of a git command run at the repository root, trailing space removed."""
    return subprocess.run(["git", *args], cwd=config.ROOT, check=True, capture_output=True, text=True).stdout.rstrip()


def head_commit() -> tuple[str, str]:
    """Return (HEAD's full hash, HEAD's commit time in ISO 8601)."""
    return _git("rev-parse", "HEAD"), _git("log", "-1", "--format=%cI")


def uncommitted_changes(ignored: tuple[str, ...]) -> list[str]:
    """Return the paths git reports as changed or untracked, except the ignored ones."""
    lines = _git("status", "--porcelain", "--untracked-files=all").splitlines()
    return [line[3:] for line in lines if line[3:] not in ignored]


def main() -> None:
    """Return nothing; write the data files of web/public/data/ from results/ and a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    start = time.perf_counter()
    folder = config.WEB_DATA_DIR.relative_to(config.ROOT).as_posix()
    outputs = tuple(f"{folder}/{name}.json" for name in ("meta", *FILES))
    changes = uncommitted_changes((*outputs, f"results/{RUN_LOG}"))
    if changes:
        raise RuntimeError(f"commit or discard these changes first, so git_commit names what was read: {changes}")
    commit, committed_at = head_commit()
    run = {"seed": config.SEED, "git_commit": commit, "generated_at": committed_at,
           "sources": [f"results/{name}" for name in SOURCES.values()], "examples_per_label": N_PER_LABEL,
           "card_runs": list(CARD_RUNS)}
    print("config:", run)
    log_dates = {key: _git("log", "-1", "--format=%cI", "--", f"results/{SOURCES[key]}")
                 for key in SOURCES if key.startswith("train")}
    files = build_files(config.RESULTS_DIR, commit, committed_at, log_dates=log_dates)
    paths = write_files(files, config.WEB_DATA_DIR)
    run["example_ids"] = [e["id"] for e in files["examples"]["examples"]]
    run["file_status"] = files["meta"]["files"]
    run["outputs"] = [path.relative_to(config.ROOT).as_posix() for path in paths]
    run["bytes"] = {path.name: path.stat().st_size for path in paths}
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("examples:", run["example_ids"])
    print("status:", run["file_status"])
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, RUN_LOG)


if __name__ == "__main__":
    main()
