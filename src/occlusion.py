"""Occlusion explanations for either model: delete one word, predict again, record the drop.

A word's score is the predicted class's probability on the full text minus its probability with
that word's characters removed. Positive means the prediction weakened when the word was removed.
Words are the shared \\w+ spans, and since a span is a maximal run of word characters, deleting
one never joins its neighbours into a new word. The method only calls the model, so the same
code explains the engineered pipeline and the deep model.
"""

import argparse
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import joblib
import numpy as np
import torch

from src import config, data
from src.explain_linear import (
    E6_SOURCE, EXPLANATIONS_DIR, add_scope_arguments, explain_sample, explain_selection, sample_documents,
    sample_source, scope_tag, word_spans, write_sample_explanations, write_selection_explanations,
)

ProbaFn = Callable[[Sequence[str]], np.ndarray]  # texts -> (n, classes) probabilities
ReadUntilFn = Callable[[str], int | None]  # text -> first character the model does not read, or None
MODELS = ("linear_bigram", "distilbert")  # E2 and E3 at the main seed
BATCH_SIZE = 32
N_CHECK = 5  # validation reviews explained by the command-line sanity check


def delete_word(text: str, span: tuple[int, int]) -> str:
    """Return text with the characters of one word span removed."""
    return text[: span[0]] + text[span[1] :]


def explain_document(predict_proba: ProbaFn, text: str, read_until: int | None = None, model_name: str = "") -> dict:
    """Return per-word drops in the predicted class's probability; None for words past read_until."""
    spans = word_spans(text)
    full = predict_proba([text])[0]
    predicted = int(np.argmax(full))
    readable = [i for i, (start, _) in enumerate(spans) if read_until is None or start < read_until]
    occluded = predict_proba([delete_word(text, spans[i]) for i in readable]) if readable else np.empty((0, len(full)))
    scores: list[float | None] = [None] * len(spans)
    for i, proba in zip(readable, occluded):
        scores[i] = float(full[predicted] - proba[predicted]) + 0.0  # + 0.0 turns -0.0 into 0.0
    return {
        "tokens": [text[start:end] for start, end in spans],
        "scores": scores,
        "predicted": predicted,
        "proba": float(full[predicted]),
        "meta": {
            "method": "occlusion_delete_word",
            "model": model_name,
            "sign": "toward_predicted",
            "units": "probability",
            "n_predictions": 1 + len(readable),
            "truncated": len(readable) < len(spans),
            "words_without_score": len(spans) - len(readable),
            "spans": [list(span) for span in spans],
        },
    }


def linear_predictor(model_path: Path) -> tuple[ProbaFn, ReadUntilFn]:
    """Return (probability function, read-until function) for a saved scikit-learn pipeline."""
    pipeline = joblib.load(model_path)
    if list(pipeline.classes_) != sorted(config.LABELS):
        raise ValueError(f"classes {pipeline.classes_} are not {sorted(config.LABELS)}")
    return (lambda texts: pipeline.predict_proba(list(texts))), (lambda text: None)


def transformer_predictor(model_dir: Path, device: str = "cpu") -> tuple[ProbaFn, ReadUntilFn]:
    """Return (probability function, read-until function) for a saved DistilBERT on device."""
    from src.explain_transformer import _max_length, load_model

    model, tokenizer = load_model(model_dir, device)
    max_length = _max_length(model, tokenizer)

    def predict_proba(texts: Sequence[str]) -> np.ndarray:
        rows = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(list(texts[start : start + BATCH_SIZE]), padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            with torch.no_grad():
                rows.append(torch.softmax(model(**batch).logits, dim=-1).cpu().numpy())
        return np.concatenate(rows)

    def read_until(text: str) -> int | None:
        if len(tokenizer(text, truncation=False)["input_ids"]) <= max_length:
            return None
        offsets = tokenizer(text, truncation=True, max_length=max_length, return_offsets_mapping=True)["offset_mapping"]
        return max(end for _, end in offsets)

    return predict_proba, read_until


def load_predictor(model_name: str, models_dir: Path = config.MODELS_DIR, device: str = "cpu") -> tuple[ProbaFn, ReadUntilFn]:
    """Return the predictor pair for a saved model, chosen by whether it is a .joblib file or a directory."""
    path = models_dir / f"{model_name}.joblib"
    return linear_predictor(path) if path.exists() else transformer_predictor(models_dir / model_name, device)


def explainer(model_name: str, models_dir: Path = config.MODELS_DIR, device: str = "cpu") -> Callable[[str], dict]:
    """Return a text-to-occlusion-explanation function for one saved model."""
    predict_proba, read_until = load_predictor(model_name, models_dir, device)
    return lambda text: explain_document(predict_proba, text, read_until(text), model_name)


def explain_with(model_name: str, texts: Sequence[str], models_dir: Path = config.MODELS_DIR) -> list[dict]:
    """Return occlusion explanations of texts by one saved model."""
    explain = explainer(model_name, models_dir)
    return [explain(t) for t in texts]


def main() -> None:
    """Return nothing; explain N_CHECK validation documents, or with --e6 or --sample test ones, per model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="default: both sentiment models, or the one of --dataset")
    parser.add_argument("--n-check", type=int, default=N_CHECK)
    parser.add_argument("--dataset", choices=tuple(config.DATASETS), default="sentiment")
    add_scope_arguments(parser)
    args = parser.parse_args()
    if args.e6 and args.dataset != "sentiment":
        parser.error("--e6 documents are sentiment reviews")
    from src.explain_transformer import check_device

    check_device(args.device)
    entry = config.DATASETS[args.dataset]
    models = args.models or list(MODELS if args.dataset == "sentiment" else (entry.transformer_name,))
    start = time.perf_counter()
    config.set_seeds(config.SEED)
    torch.use_deterministic_algorithms(True)
    checked = "dev/original" if args.dataset == "sentiment" else f"{args.dataset} dev"
    documents = E6_SOURCE if args.e6 else sample_source(args.sample, args.dataset) if args.sample else f"first {args.n_check} of {checked}"
    run = {"models": models, "seed": config.SEED, "batch_size": BATCH_SIZE, "device": args.device, "documents": documents}
    if args.dataset != "sentiment":
        run["dataset"] = args.dataset
    print("config:", run)
    run["outputs"] = []
    sampled = sample_documents(args.sample, args.dataset) if args.sample else []
    prefix = "" if args.dataset == "sentiment" else f"{args.dataset}_"
    for name in models:
        explain = explainer(name, entry.models_dir, args.device)
        if args.e6:
            results = explain_selection(explain, data.load_selection())
            path = write_selection_explanations(results, f"e6_occlusion_{name}")
        elif args.sample:
            results = explain_sample(explain, sampled)
            path = write_sample_explanations(results, f"occlusion_{name}", args.sample, args.dataset)
        else:
            texts, _, _ = data.load_dataset_split(args.dataset, "dev")  # validation only: no test set is touched
            results = [explain(t) for t in texts[: args.n_check]]
            path = data.write_json({"documents": results}, f"{EXPLANATIONS_DIR}/{prefix}occlusion_{name}_dev_check.json")
        run["outputs"].append(path.relative_to(config.ROOT).as_posix())
        print(f"{name}: {sum(r['meta']['n_predictions'] for r in results)} predictions")
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, f"occlusion{'_e6' if args.e6 else scope_tag(args.dataset, args.sample)}_run_log.json")


if __name__ == "__main__":
    main()
