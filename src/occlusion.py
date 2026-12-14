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
from src.explain_linear import EXPLANATIONS_DIR, word_spans

ProbaFn = Callable[[Sequence[str]], np.ndarray]  # texts -> (n, 2) class probabilities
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
    occluded = predict_proba([delete_word(text, spans[i]) for i in readable]) if readable else np.empty((0, 2))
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


def transformer_predictor(model_dir: Path) -> tuple[ProbaFn, ReadUntilFn]:
    """Return (probability function, read-until function) for a saved DistilBERT, on CPU."""
    from src.explain_transformer import _max_length, load_model

    model, tokenizer = load_model(model_dir)
    max_length = _max_length(model, tokenizer)

    def predict_proba(texts: Sequence[str]) -> np.ndarray:
        rows = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(list(texts[start : start + BATCH_SIZE]), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            with torch.no_grad():
                rows.append(torch.softmax(model(**batch).logits, dim=-1).numpy())
        return np.concatenate(rows)

    def read_until(text: str) -> int | None:
        if len(tokenizer(text, truncation=False)["input_ids"]) <= max_length:
            return None
        offsets = tokenizer(text, truncation=True, max_length=max_length, return_offsets_mapping=True)["offset_mapping"]
        return max(end for _, end in offsets)

    return predict_proba, read_until


def load_predictor(model_name: str, models_dir: Path = config.MODELS_DIR) -> tuple[ProbaFn, ReadUntilFn]:
    """Return the predictor pair for a saved model, chosen by whether it is a .joblib file or a directory."""
    path = models_dir / f"{model_name}.joblib"
    return linear_predictor(path) if path.exists() else transformer_predictor(models_dir / model_name)


def explain_with(model_name: str, texts: Sequence[str], models_dir: Path = config.MODELS_DIR) -> list[dict]:
    """Return occlusion explanations of texts by one saved model."""
    predict_proba, read_until = load_predictor(model_name, models_dir)
    return [explain_document(predict_proba, t, read_until(t), model_name) for t in texts]


def main() -> None:
    """Return nothing; explain the first N_CHECK validation reviews with each model and write the run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--n-check", type=int, default=N_CHECK)
    args = parser.parse_args()
    start = time.perf_counter()
    config.set_seeds(config.SEED)
    torch.use_deterministic_algorithms(True)
    texts, _, _ = data.load_split("dev", "original")  # validation only: no test set is touched
    run = {"models": args.models, "seed": config.SEED, "batch_size": BATCH_SIZE, "device": "cpu", "documents": f"first {args.n_check} of dev/original"}
    print("config:", run)
    run["outputs"] = []
    for name in args.models:
        results = explain_with(name, texts[: args.n_check])
        path = data.write_json({"documents": results}, f"{EXPLANATIONS_DIR}/occlusion_{name}_dev_check.json")
        run["outputs"].append(path.relative_to(config.ROOT).as_posix())
        print(f"{name}: {sum(r['meta']['n_predictions'] for r in results)} predictions")
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, "occlusion_run_log.json")


if __name__ == "__main__":
    main()
