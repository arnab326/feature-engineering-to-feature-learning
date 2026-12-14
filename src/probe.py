"""F5: layer-wise linear probing of DistilBERT, pretrained and fine-tuned on sentiment.

DistilBERT has six transformer layers, so each review gives SEVEN hidden states: the embedding
output (layer 0) and layers 1-6. Each state is mean-pooled over the review's non-padding tokens and
cached under models/probe_cache/, so the probes rerun in seconds without loading a model.

Documents: the original version of the sentiment train split. No test set is read. The fine-tuned
model was trained on these reviews and labels, so its sentiment probe measures what is decodable on
documents it was fitted to; the run log says so.

Properties, one class label per review:
- length: word pieces without [CLS]/[SEP], untruncated, cut into thirds;
- depth: mean dependency-tree depth over the review's sentences (spaCy en_core_web_sm), in thirds;
- sentiment: the review's label.
Thirds are cut at the 1/3 and 2/3 quantiles of the probe-train portion only (our rule).

Each (variant, layer, property) gets one probe: StandardScaler + logistic regression, no hidden
layer, C left at 1.0 (ours, not tuned), fitted on a stratified 70% probe-train portion and scored
on the other 30%. Two baselines in the same row: the majority class of probe-train scored on
probe-test, and a control task (Hewitt and Liang, 2019, simplified): the same probe fitted to a
seeded permutation of the property's labels, so the class distribution is identical but the link
to the text is gone. selectivity = accuracy - control_accuracy. A probe shows that a property is
linearly decodable, not that the model uses it.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config, data
from src.explain_transformer import check_device

N_STATES = 7  # embedding output + six transformer layers
VARIANTS = ("pretrained", "finetuned")
PROPERTIES = ("length", "depth", "sentiment")
PRETRAINED_NAME = "distilbert-base-uncased"
PRETRAINED_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"  # pinned hub commit
SPACY_MODEL = "en_core_web_sm"
SPLIT, VERSION = "train", "original"
PROBE_TEST_SIZE = 0.3
PROBE_C = 1.0  # ours, left at scikit-learn's default and not tuned
PROBE_MAX_ITER = 5000
BATCH_SIZE = 16
CACHE_DIR = config.MODELS_DIR / "probe_cache"
OUTPUT = "probing.csv"
PROPERTY_NOTES = {
    "length": "word pieces without special tokens, untruncated; thirds",
    "depth": f"mean dependency-tree depth over sentences, {SPACY_MODEL}; thirds",
    "sentiment": "the review's label",
}
COLUMNS = ["variant", "layer", "property", "accuracy", "majority", "control_accuracy", "selectivity"]


def load_variant(variant: str, device: str = "cpu"):
    """Return (model in eval mode, fast tokeniser) for the pretrained or the fine-tuned DistilBERT."""
    if variant == "finetuned":
        return config.load_transformer("sentiment", config.SEED, device)
    if variant != "pretrained":
        raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_NAME, revision=PRETRAINED_REVISION)
    model = AutoModel.from_pretrained(PRETRAINED_NAME, revision=PRETRAINED_REVISION).to(device).eval()
    return model, tokenizer


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return each row's mean over the positions where mask is 1, shape (batch, dim)."""
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1)


@torch.no_grad()
def hidden_states(
    model, tokenizer, texts: Sequence[str], max_length: int, batch_size: int = BATCH_SIZE, device: str = "cpu"
) -> np.ndarray:
    """Return mean-pooled hidden states, shape (n_texts, n_layers + 1, dim), float32."""
    expected = model.config.n_layers + 1
    out = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            list(texts[start : start + batch_size]), truncation=True, max_length=max_length, padding=True, return_tensors="pt"
        ).to(device)
        states = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True).hidden_states
        if len(states) != expected:
            raise ValueError(f"expected {expected} hidden states, got {len(states)}")
        out.append(torch.stack([mean_pool(h, batch["attention_mask"]) for h in states], dim=1).float().cpu().numpy())
    return np.concatenate(out)


def cache_path(variant: str, limit: int | None) -> Path:
    """Return the .npz file caching one variant's pooled states."""
    tag = f"_limit{limit}" if limit else ""
    return CACHE_DIR / f"{variant}_{SPLIT}_{VERSION}{tag}.npz"


def cached_states(
    variant: str, ids: list[int], texts: list[str], max_length: int, batch_size: int, device: str, limit: int | None, recache: bool
) -> np.ndarray:
    """Return one variant's pooled states, read from the cache when it matches, else computed and cached."""
    path = cache_path(variant, limit)
    if path.exists() and not recache:
        stored = np.load(path)
        if stored["ids"].tolist() == ids and int(stored["max_length"]) == max_length:
            print(f"read cached states: {config.display_path(path)}")
            return stored["states"]
        print(f"cache {config.display_path(path)} does not match these documents; recomputing")
    model, tokenizer = load_variant(variant, device)
    start = time.perf_counter()
    states = hidden_states(model, tokenizer, texts, max_length, batch_size, device)
    print(f"{variant}: {states.shape} in {time.perf_counter() - start:.0f}s")
    if states.shape[1] != N_STATES:
        raise ValueError(f"{variant} gave {states.shape[1]} hidden states, DistilBERT has {N_STATES}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), states=states, max_length=max_length)
    return states


def length_tokens(texts: Sequence[str], tokenizer) -> np.ndarray:
    """Return each text's number of word pieces, without special tokens and without truncation."""
    return np.array([len(ids) for ids in tokenizer(list(texts), add_special_tokens=False)["input_ids"]])


def tree_depth(sentence) -> int:
    """Return the depth of a parsed spaCy sentence: tokens on its longest root-to-leaf path."""
    return 1 + max(sum(1 for _ in token.ancestors) for token in sentence)


def doc_depth(doc) -> float:
    """Return the mean tree depth over a parsed document's sentences."""
    return float(np.mean([tree_depth(sentence) for sentence in doc.sents]))


def cached_depths(ids: list[int], texts: list[str], limit: int | None, recache: bool) -> np.ndarray:
    """Return each text's mean parse depth, read from the cache when it matches, else parsed and cached."""
    import spacy

    tag = f"_limit{limit}" if limit else ""
    path = CACHE_DIR / f"depth_{SPLIT}_{VERSION}{tag}.json"
    nlp = spacy.load(SPACY_MODEL)
    version = f"{SPACY_MODEL}-{nlp.meta['version']}"
    if path.exists() and not recache:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["ids"] == ids and stored["parser"] == version:
            print(f"read cached depths: {config.display_path(path)}")
            return np.array(stored["depths"])
    depths = [doc_depth(doc) for doc in nlp.pipe(texts, batch_size=64)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"parser": version, "ids": ids, "depths": depths}) + "\n", encoding="utf-8")
    return np.array(depths)


def thirds(values: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Return labels 0/1/2 from cut points at the 1/3 and 2/3 quantiles of values[train_idx] only."""
    cuts = np.quantile(values[train_idx], [1 / 3, 2 / 3])
    return np.digitize(values, cuts, right=True)


def control_labels(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a random permutation of labels: the same class counts, no link to the documents."""
    return rng.permutation(labels)


def probe_split(labels: Sequence[int], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (probe-train, probe-test) positions: 70/30, stratified on labels, seeded."""
    positions = np.arange(len(labels))
    return train_test_split(positions, test_size=PROBE_TEST_SIZE, stratify=labels, random_state=seed)


def limit_positions(labels: Sequence[int], limit: int, seed: int) -> list[int]:
    """Return the sorted positions of a seeded subset of limit documents, stratified on labels."""
    if limit >= len(labels):
        return list(range(len(labels)))
    kept, _ = train_test_split(np.arange(len(labels)), train_size=limit, stratify=labels, random_state=seed)
    return sorted(kept.tolist())


def fit_probe(X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, seed: int) -> float:
    """Return probe-test accuracy of a linear probe fitted on probe-train only."""
    probe = Pipeline([
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(C=PROBE_C, max_iter=PROBE_MAX_ITER, random_state=seed)),
    ])
    probe.fit(X[train_idx], y[train_idx])
    return float((probe.predict(X[test_idx]) == y[test_idx]).mean())


def majority_accuracy(y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> float:
    """Return probe-test accuracy of always predicting probe-train's most frequent class."""
    classes, counts = np.unique(y[train_idx], return_counts=True)
    return float((y[test_idx] == classes[np.argmax(counts)]).mean())


def property_labels(
    raw: dict[str, np.ndarray], train_idx: np.ndarray, seed: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return ({property: labels}, {property: control labels}); controls drawn in PROPERTIES order."""
    labels = {name: (raw[name] if name == "sentiment" else thirds(raw[name], train_idx)) for name in raw}
    rng = np.random.default_rng(seed)
    controls = {name: control_labels(labels[name], rng) for name in PROPERTIES if name in labels}
    return labels, controls


def probing_table(
    states: dict[str, np.ndarray], labels: dict[str, np.ndarray], controls: dict[str, np.ndarray],
    train_idx: np.ndarray, test_idx: np.ndarray, seed: int,
) -> pd.DataFrame:
    """Return one row per (variant, layer, property) with accuracy, both baselines and selectivity."""
    rows = []
    for variant, X_all in states.items():
        for layer in range(X_all.shape[1]):
            X = X_all[:, layer, :]
            for name in labels:
                accuracy = fit_probe(X, labels[name], train_idx, test_idx, seed)
                control = fit_probe(X, controls[name], train_idx, test_idx, seed)
                rows.append({
                    "variant": variant, "layer": layer, "property": name, "accuracy": accuracy,
                    "majority": majority_accuracy(labels[name], train_idx, test_idx),
                    "control_accuracy": control, "selectivity": accuracy - control,
                })
    return pd.DataFrame(rows, columns=COLUMNS)


def property_figure(table: pd.DataFrame, name: str, path: Path) -> Path:
    """Return the path of a line chart of one property's probe accuracy over the seven hidden states."""
    figure = Figure(figsize=(6, 4))
    ax = figure.add_subplot()
    part = table[table["property"] == name]
    for i, variant in enumerate(part["variant"].unique()):
        rows = part[part["variant"] == variant].sort_values("layer")
        ax.plot(rows["layer"], rows["accuracy"], "-o", color=f"C{i}", label=f"{variant}: accuracy")
        ax.plot(rows["layer"], rows["control_accuracy"], "--x", color=f"C{i}", label=f"{variant}: control task")
    ax.axhline(part["majority"].iloc[0], color="grey", linestyle=":", label="majority class")
    ax.set_xticks(range(N_STATES), ["emb", "1", "2", "3", "4", "5", "6"])
    ax.set_xlabel("hidden state (embedding output, then transformer layers 1-6)")
    ax.set_ylabel("probe-test accuracy")
    ax.set_title(f"F5: probing for {name}, 7 hidden states")
    ax.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.02, 1.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return path


def output_tag(seed: int, limit: int | None) -> str:
    """Return the suffix of every output name: empty for the full run at SEED."""
    return config.seed_suffix(seed) + (f"_limit{limit}" if limit else "")


def main() -> None:
    """Return nothing; write results/probing.csv, one figure per property and a run log."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--properties", nargs="+", choices=PROPERTIES, default=list(PROPERTIES))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=None, help="default: the fine-tuned tokeniser's model_max_length")
    parser.add_argument("--limit", type=int, default=None, help="a seeded, stratified subset of N train reviews (smoke test; outputs are tagged)")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--recache", action="store_true", help="recompute hidden states and depths")
    args = parser.parse_args()
    start = time.perf_counter()
    config.set_seeds(args.seed)
    torch.use_deterministic_algorithms(True)
    device = check_device(args.device)

    texts, sentiment, ids = data.load_split(SPLIT, VERSION)
    if args.limit:
        kept = limit_positions(sentiment, args.limit, args.seed)
        texts, sentiment, ids = [texts[i] for i in kept], [sentiment[i] for i in kept], [ids[i] for i in kept]
    _, tokenizer = config.load_transformer("sentiment", config.SEED, "cpu")
    max_length = args.max_length or tokenizer.model_max_length
    train_idx, test_idx = probe_split(sentiment, args.seed)
    run = {
        "seed": args.seed,
        "documents": f"sentiment {SPLIT}/{VERSION}, {len(ids)} reviews; the fine-tuned model was trained on them",
        "probe_split": {"train": len(train_idx), "test": len(test_idx), "stratified_on": "sentiment"},
        "variants": {"pretrained": f"{PRETRAINED_NAME}@{PRETRAINED_REVISION}", "finetuned": "models/distilbert (E3, seed 13)"},
        "hidden_states": f"{N_STATES}: embedding output + 6 transformer layers, mean-pooled over non-padding tokens",
        "max_length": max_length,
        "properties": {name: PROPERTY_NOTES[name] for name in PROPERTIES if name in args.properties},
        "thirds": "cut at the 1/3 and 2/3 quantiles of probe-train only (ours)",
        "probe": f"StandardScaler + LogisticRegression(C={PROBE_C}, max_iter={PROBE_MAX_ITER}); C is ours, not tuned",
        "baselines": "majority class of probe-train scored on probe-test; control task = same probe on a seeded label permutation",
        "device": device,
        "batch_size": args.batch_size,
    }
    print("config:", json.dumps(run, indent=2))

    raw = {"length": length_tokens(texts, tokenizer), "sentiment": np.array(sentiment)}
    if "depth" in args.properties:
        raw["depth"] = cached_depths(ids, texts, args.limit, args.recache)
    raw = {name: raw[name] for name in PROPERTIES if name in args.properties}
    labels, controls = property_labels(raw, train_idx, args.seed)
    states = {
        v: cached_states(v, ids, texts, max_length, args.batch_size, device, args.limit, args.recache)
        for v in VARIANTS if v in args.variants
    }
    table = probing_table(states, labels, controls, train_idx, test_idx, args.seed)

    tag = output_tag(args.seed, args.limit)
    path = config.RESULTS_DIR / OUTPUT.replace(".csv", f"{tag}.csv")
    table.to_csv(path, index=False, lineterminator="\n")
    print(table.to_string(index=False))
    figures = [property_figure(table, n, config.RESULTS_DIR / "figures" / f"probing_{n}{tag}.png") for n in labels]
    run["class_counts"] = {n: np.bincount(labels[n]).tolist() for n in labels}
    run["thirds_cut_points"] = {
        n: np.quantile(raw[n][train_idx], [1 / 3, 2 / 3]).tolist() for n in labels if n != "sentiment"
    }
    run["rows"] = len(table)
    run["outputs"] = [p.relative_to(config.ROOT).as_posix() for p in [path, *figures]]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, f"probing{tag}_run_log.json")


if __name__ == "__main__":
    main()
