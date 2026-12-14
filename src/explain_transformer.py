"""Explanations for the deep model (E3): Integrated Gradients summed from subwords into words.

Captum's LayerIntegratedGradients is run on the word-embedding layer, toward the predicted class's
logit. The baseline keeps [CLS] and [SEP] and replaces every other token with [PAD] (or [MASK]).
Each subword's attribution is added to the word span(s) its characters fall in. Attribution on
[CLS], [SEP] and punctuation belongs to no word and is reported as `unassigned`, so the totals
can be checked against the convergence delta.
"""

import argparse
import math
import os
import time
from pathlib import Path

import torch
from captum.attr import LayerIntegratedGradients

from src import config, data
from src.explain_linear import (
    E6_SOURCE, EXPLANATIONS_DIR, add_scope_arguments, explain_sample, explain_selection, sample_documents,
    sample_source, scope_tag, word_spans, write_sample_explanations, write_selection_explanations,
)

MODEL = "distilbert"  # E3 at the main seed
N_STEPS = 50
BASELINES = ("pad", "mask")
INTERNAL_BATCH_SIZE = 10  # fixed so results do not depend on how steps are batched
N_CHECK = 5  # validation reviews explained by the command-line sanity check


def check_device(device: str) -> str:
    """Return device, after refusing a missing GPU and allowing deterministic CUDA kernels."""
    if device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required by use_deterministic_algorithms
        if not torch.cuda.is_available():
            raise ValueError("--device cuda was asked for, but torch sees no GPU")
    return device


def load_model(model_dir: Path, device: str = "cpu"):
    """Return (model in eval mode on device, fast tokeniser) from a save_pretrained directory."""
    return config.load_model_dir(model_dir, device)


def baseline_ids(input_ids: torch.Tensor, special_mask: torch.Tensor, tokenizer, baseline: str) -> torch.Tensor:
    """Return input_ids with every non-special token replaced by [PAD] or [MASK]."""
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}, not {baseline!r}")
    fill = tokenizer.pad_token_id if baseline == "pad" else tokenizer.mask_token_id
    return torch.where(special_mask.bool(), input_ids, torch.full_like(input_ids, fill))


def aggregate_to_words(
    offsets: list[tuple[int, int]], token_scores: list[float], spans: list[tuple[int, int]]
) -> tuple[list[float | None], float]:
    """Return (per-word sums of subword scores, None for words no subword touches; score left unassigned)."""
    words: list[float | None] = [None] * len(spans)
    unassigned = 0.0
    for (start, end), score in zip(offsets, token_scores):
        hits = [i for i, (s, e) in enumerate(spans) if start < e and s < end] if end > start else []
        if not hits:
            unassigned += score
            continue
        for i in hits:  # a subword crossing a word boundary is shared equally
            words[i] = (words[i] or 0.0) + score / len(hits)
    return words, unassigned


def _max_length(model, tokenizer) -> int:
    """Return the length the model was trained to read."""
    return min(tokenizer.model_max_length, model.config.max_position_embeddings)


def explain_document(
    model, tokenizer, text: str, baseline: str = "pad", n_steps: int = N_STEPS, model_name: str = MODEL
) -> dict:
    """Return per-word Integrated Gradients toward the predicted class, with the convergence delta."""
    max_length = _max_length(model, tokenizer)
    encoded = tokenizer(
        text, truncation=True, max_length=max_length, return_offsets_mapping=True,
        return_special_tokens_mask=True, return_tensors="pt",
    )
    input_ids, mask = encoded["input_ids"].to(model.device), encoded["attention_mask"].to(model.device)
    reference = baseline_ids(input_ids, encoded["special_tokens_mask"].to(model.device), tokenizer, baseline)

    def forward(ids: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids, attention_mask=attention.expand(ids.shape[0], -1)).logits

    with torch.no_grad():
        logits, reference_logits = forward(input_ids, mask)[0], forward(reference, mask)[0]
    predicted = int(logits.argmax())
    attributions, delta = LayerIntegratedGradients(forward, model.get_input_embeddings()).attribute(
        inputs=input_ids, baselines=reference, additional_forward_args=(mask,), target=predicted,
        n_steps=n_steps, internal_batch_size=INTERNAL_BATCH_SIZE, return_convergence_delta=True,
    )
    token_scores = attributions.sum(dim=-1)[0].tolist()
    spans = word_spans(text)
    scores, unassigned = aggregate_to_words(encoded["offset_mapping"][0].tolist(), token_scores, spans)
    full_length = len(tokenizer(text, truncation=False)["input_ids"])
    return {
        "tokens": [text[start:end] for start, end in spans],
        "scores": scores,
        "predicted": predicted,
        "proba": float(torch.softmax(logits, dim=-1)[predicted]),
        "meta": {
            "method": "layer_integrated_gradients",
            "model": model_name,
            "sign": "toward_predicted",
            "units": "logit",
            "target": predicted,
            "layer": "word embeddings",
            "baseline": f"{baseline}, keeping [CLS] and [SEP]",
            "n_steps": n_steps,
            "convergence_delta": float(delta[0]),
            "logit_target": float(logits[predicted]),
            "baseline_logit_target": float(reference_logits[predicted]),
            "unassigned": unassigned,
            "n_subwords": int(input_ids.shape[1]),
            "max_length": max_length,
            "truncated": full_length > max_length,
            "words_without_score": sum(score is None for score in scores),
            "spans": [list(span) for span in spans],
        },
    }


def check_summary(results: list[dict]) -> dict:
    """Return the largest absolute convergence delta and how many explanations were truncated."""
    deltas = [abs(r["meta"]["convergence_delta"]) for r in results]
    return {
        "n_documents": len(results),
        "max_abs_convergence_delta": max(deltas),
        "max_abs_delta_over_logit_gap": max(
            abs(r["meta"]["convergence_delta"]) / max(abs(r["meta"]["logit_target"] - r["meta"]["baseline_logit_target"]), 1e-12)
            for r in results
        ),
        "n_truncated": sum(r["meta"]["truncated"] for r in results),
        "all_finite": all(math.isfinite(d) for d in deltas),
    }


def run_log_name(e6: bool, n_steps: int, tag: str = "") -> str:
    """Return the run-log filename; a non-default n_steps gets its own, so E9 keeps the E6 log."""
    steps = "" if n_steps == N_STEPS else f"_steps{n_steps}"
    return f"explain_transformer{'_e6' if e6 else tag}{steps}_run_log.json"


def main() -> None:
    """Return nothing; explain N_CHECK validation documents, or with --e6 or --sample test ones, and write the run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--baseline", choices=BASELINES, default="pad")
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--n-check", type=int, default=N_CHECK)
    parser.add_argument("--dataset", choices=tuple(config.DATASETS), default="sentiment")
    add_scope_arguments(parser)
    args = parser.parse_args()
    if args.e6 and args.dataset != "sentiment":
        parser.error("--e6 documents are sentiment reviews")
    check_device(args.device)
    start = time.perf_counter()
    config.set_seeds(config.SEED)
    torch.use_deterministic_algorithms(True)
    model_dir = config.DATASETS[args.dataset].models_dir / args.model
    model, tokenizer = load_model(model_dir, args.device)
    checked = "dev/original" if args.dataset == "sentiment" else f"{args.dataset} dev"
    documents = E6_SOURCE if args.e6 else sample_source(args.sample, args.dataset) if args.sample else f"first {args.n_check} of {checked}"
    run = {
        "model": args.model,
        "model_path": config.display_path(model_dir),
        "seed": getattr(model.config, "seed", config.SEED),
        "baseline": args.baseline,
        "n_steps": args.n_steps,
        "internal_batch_size": INTERNAL_BATCH_SIZE,
        "max_length": _max_length(model, tokenizer),
        "device": args.device,
        "documents": documents,
    }
    if args.dataset != "sentiment":
        run["dataset"] = args.dataset
    print("config:", run)
    explain = lambda text: explain_document(model, tokenizer, text, args.baseline, args.n_steps, args.model)
    name = f"ig_{args.model}_{args.baseline}_steps{args.n_steps}"
    if args.e6:
        results = explain_selection(explain, data.load_selection())
        path = write_selection_explanations(results, f"e6_{name}")
    elif args.sample:
        results = explain_sample(explain, sample_documents(args.sample, args.dataset))
        path = write_sample_explanations(results, name, args.sample, args.dataset)
    else:
        texts, _, _ = data.load_dataset_split(args.dataset, "dev")  # validation only: no test set is touched
        results = [explain(t) for t in texts[: args.n_check]]
        prefix = "" if args.dataset == "sentiment" else f"{args.dataset}_"
        path = data.write_json({"summary": check_summary(results), "documents": results}, f"{EXPLANATIONS_DIR}/{prefix}{name}_dev_check.json")
    run["summary"] = check_summary(results)
    run["outputs"] = [path.relative_to(config.ROOT).as_posix()]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("summary:", run["summary"], f"in {run['runtime_seconds']}s")
    data.write_json(run, run_log_name(args.e6, args.n_steps, scope_tag(args.dataset, args.sample)))


if __name__ == "__main__":
    main()
