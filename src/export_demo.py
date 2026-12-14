"""Build web/public/data/demo.json for the website from results/ only.

Every number in the file comes from a file under results/ that a script in this repository wrote;
the website types no number by hand (rule 9). Before reading anything, every source file is
checked to exist, and all missing ones are named in one error. No default is ever substituted.
Means over documents are computed here from the per-document CSVs. git_commit and generated_at
are HEAD's hash and commit time, and the export refuses to run while the working tree has other
uncommitted changes, so the hash names the results that were read. Committing demo.json then
makes a newer commit; the file's source note says so.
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
from src.overlap import edit_spans, words

SOURCES = {
    "metrics": "metrics_summary.csv",
    "overlap": "overlap.csv",
    "faithfulness": "faithfulness.csv",
    "documents": "e6_documents.json",
    "linear_bigram": "explanations/e6_linear_bigram.json",
    "distilbert": "explanations/e6_ig_distilbert_pad_steps50.json",
    "invented_word": "explanations/invented_word.json",
    "dataset": "dataset_summary.json",
}
METHODS = {"linear_bigram": "contribution", "distilbert": "integrated_gradients"}
METRICS = ("accuracy", "macro_f1")
K_LABELS = ("1", "5", "10", "20%")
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


def metrics_section(path: Path) -> list[dict]:
    """Return the across-seed mean and sample std of accuracy and macro-F1 on both test sets."""
    table = pd.read_csv(path)
    rows = table[(table["split"] == "test") & table["metric"].isin(METRICS)]
    if rows.empty:
        raise ValueError(f"{path}: no test rows for {METRICS}")
    return _records(rows[["experiment", "model", "version", "metric", "n_seeds", "seeds", "mean", "std_sample"]])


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


def sentiment_summary(path: Path) -> dict:
    """Return the dataset summary without the AG News section, which the site does not show yet."""
    return {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k != "ag_news"}


def build_demo(results_dir: Path, commit: str, committed_at: str) -> dict:
    """Return the demo content built from results_dir alone, stamped with the given commit."""
    paths = check_sources(results_dir)
    return {
        "source": f"generated by python -m src.export_demo from results/ at commit {commit}; "
                  "the commit that adds this file is newer",
        "generated_at": committed_at,
        "git_commit": commit,
        "labels": {str(k): v for k, v in config.LABELS.items()},
        "metrics_summary": metrics_section(paths["metrics"]),
        "overlap": overlap_section(paths["overlap"]),
        "faithfulness": faithfulness_section(paths["faithfulness"]),
        "examples": examples_section(paths),
        "invented_word": invented_word_section(paths["invented_word"]),
        "dataset_summary": sentiment_summary(paths["dataset"]),
    }


def write_demo(demo: dict, path: Path) -> Path:
    """Return path after writing demo as JSON; NaN or infinity raises instead of being written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(demo, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return path


def _git(*args: str) -> str:
    """Return the stripped output of a git command run at the repository root."""
    return subprocess.run(["git", *args], cwd=config.ROOT, check=True, capture_output=True, text=True).stdout.strip()


def head_commit() -> tuple[str, str]:
    """Return (HEAD's full hash, HEAD's commit time in ISO 8601)."""
    return _git("rev-parse", "HEAD"), _git("log", "-1", "--format=%cI")


def uncommitted_changes(ignored: tuple[str, ...]) -> list[str]:
    """Return the paths git reports as changed or untracked, except the ignored ones."""
    lines = _git("status", "--porcelain", "--untracked-files=all").splitlines()
    return [line[3:] for line in lines if line[3:] not in ignored]


def main() -> None:
    """Return nothing; write web/public/data/demo.json from results/ and a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    start = time.perf_counter()
    output = config.DEMO_JSON.relative_to(config.ROOT).as_posix()
    changes = uncommitted_changes((output, f"results/{RUN_LOG}"))
    if changes:
        raise RuntimeError(f"commit or discard these changes first, so git_commit names what was read: {changes}")
    commit, committed_at = head_commit()
    run = {"seed": config.SEED, "git_commit": commit, "generated_at": committed_at,
           "sources": [f"results/{name}" for name in SOURCES.values()], "examples_per_label": N_PER_LABEL}
    print("config:", run)
    demo = build_demo(config.RESULTS_DIR, commit, committed_at)
    path = write_demo(demo, config.DEMO_JSON)
    run["example_ids"] = [e["id"] for e in demo["examples"]]
    run["outputs"] = [path.relative_to(config.ROOT).as_posix()]
    run["bytes"] = path.stat().st_size
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("examples:", run["example_ids"])
    print("wrote:", *run["outputs"], f"({run['bytes']} bytes) in {run['runtime_seconds']}s")
    data.write_json(run, RUN_LOG)


if __name__ == "__main__":
    main()
