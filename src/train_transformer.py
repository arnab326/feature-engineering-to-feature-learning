"""E3 and F3: fine-tune DistilBERT on a training split, with the epoch chosen on validation.

--dataset picks the data, labels and model directory from config.DATASETS; the hyperparameters are
the same for every dataset. --limit is for smoke tests and writes only under models/smoke/.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src import config, data, evaluate

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_NAME = "distilbert"  # the key src/evaluate.py maps to E3
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
EPOCHS = 3
PATIENCE = 1  # stop after this many epochs without a validation improvement
WEIGHT_DECAY = 0.0
WARMUP_STEPS = 0
SELECTION_METRIC = "macro_f1"
MAX_TRUNCATED_PERCENT = 5.0  # max_length rule: the smallest measured length that cuts off fewer train reviews
SUMMARY_PATH = config.RESULTS_DIR / "dataset_summary.json"
MIN_VALIDATION_ACCURACY = 0.55  # at or below this the labels or data are likely wrong


def read_max_length(summary_path: Path = SUMMARY_PATH, dataset: str = "sentiment") -> tuple[int, float]:
    """Return (the smallest measured max_length truncating under the limit on the training texts, its percent)."""
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if dataset != "sentiment":  # phase 1's figures are at the top level, other datasets under their name
        summary = summary[dataset]
    measured = summary["lengths"]["train"]["original"]["truncated_percent"]
    for length, percent in sorted((int(k), v) for k, v in measured.items()):
        if percent < MAX_TRUNCATED_PERCENT:
            return length, percent
    raise ValueError(f"no measured max_length truncates under {MAX_TRUNCATED_PERCENT}% of train reviews")


def make_loader(
    tokenizer, texts: list[str], labels: list[int], max_length: int, shuffle: bool, seed: int = config.SEED,
    batch_size: int = BATCH_SIZE,
) -> DataLoader:
    """Return a DataLoader of (input_ids, attention_mask, labels), shuffled with a seeded generator."""
    encoded = tokenizer(texts, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], torch.tensor(labels))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def train_epoch(model, loader: DataLoader, optimizer, scheduler, device: str) -> float:
    """Return the mean training loss over one pass through the loader."""
    model.train()
    total = 0.0
    for input_ids, attention_mask, labels in loader:
        optimizer.zero_grad()
        output = model(
            input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), labels=labels.to(device)
        )
        output.loss.backward()
        optimizer.step()
        scheduler.step()
        total += output.loss.item()
    return total / len(loader)


def predict(model, loader: DataLoader, device: str) -> list[int]:
    """Return the predicted label of every document in the loader, in order."""
    model.eval()
    labels: list[int] = []
    with torch.no_grad():
        for input_ids, attention_mask, _ in loader:
            logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits
            labels.extend(logits.argmax(dim=-1).tolist())
    return labels


def is_improvement(best: float | None, score: float) -> bool:
    """Return whether score beats best; a tie keeps the earlier epoch."""
    return best is None or score > best


def describe_device(device: str) -> str:
    """Return the device name, with the GPU model when there is one."""
    return f"cuda ({torch.cuda.get_device_name(0)})" if device == "cuda" else device


def load_part(dataset: str, split: str, repo_dir: Path, limit: int | None) -> data.Split:
    """Return one training or validation part of a dataset, cut to its first `limit` documents if given."""
    if dataset == "sentiment":
        texts, labels, ids = data.load_split(split, "original", repo_dir)
    else:
        texts, labels, ids = data.load_dataset_split(dataset, split)
    return texts[:limit], labels[:limit], ids[:limit]


def train(
    model_name: str = MODEL_NAME,
    max_length: int | None = None,
    epochs: int = EPOCHS,
    repo_dir: Path = data.REPO_DIR,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
    seed: int = config.SEED,
    dataset: str = "sentiment",
    limit: int | None = None,
    device: str | None = None,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Return the training report, after saving the best epoch's model, its metrics and the run log."""
    start = time.perf_counter()
    entry = config.dataset_config(dataset)
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be at least 1, not {limit}")
    # a --limit run is a smoke test: by default it must not overwrite a real model or result
    models_dir = models_dir or (evaluate.smoke_dir(dataset) if limit else entry.models_dir)
    results_dir = results_dir or (evaluate.smoke_dir(dataset) / "results" if limit else config.RESULTS_DIR)
    labels = entry.labels
    config.set_seeds(seed)  # before from_pretrained, so the new classification head is seeded too
    truncated, rule = None, "given on the command line"
    if max_length is None:
        max_length, truncated = read_max_length(dataset=dataset)
        data_name = "train/original" if dataset == "sentiment" else f"{dataset} train"
        rule = f"smallest measured length truncating under {MAX_TRUNCATED_PERCENT}% of {data_name}"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    name = entry.transformer_name + config.seed_suffix(seed)
    # only these two parts are ever loaded here: no test set is touched
    train_split = load_part(dataset, "train", repo_dir, limit)
    dev_split = load_part(dataset, "dev", repo_dir, limit)
    run = {
        "experiment": evaluate.DATASET_EXPERIMENTS[dataset][OUTPUT_NAME],
        "model": name,
        "base_model": model_name,
        "seed": seed,
        "max_length": max_length,
        "max_length_rule": rule,
        "train_truncated_percent": truncated,
        "learning_rate": LEARNING_RATE,
        "batch_size": batch_size,
        "max_epochs": epochs,
        "patience": PATIENCE,
        "optimizer": "AdamW",
        "weight_decay": WEIGHT_DECAY,
        "schedule": "linear decay to 0",
        "warmup_steps": WARMUP_STEPS,
        "selection": f"validation {SELECTION_METRIC}, best epoch kept",
        "train_data": "train/original" if dataset == "sentiment" else f"{dataset} train",
        "validation_data": "dev/original" if dataset == "sentiment" else f"{dataset} dev",
        "split_sizes": {"train": len(train_split[0]), "validation": len(dev_split[0])},
        "device": describe_device(device),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "determinism_note": "identical on repeated CPU runs; some CUDA kernels are not bitwise deterministic",
    }
    if dataset != "sentiment":
        run["dataset"] = dataset
    if limit:
        run["limit"] = limit
    print("config:", json.dumps(run))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.model_max_length = max_length  # src/evaluate.py truncates at this length
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=labels,
        label2id={label: index for index, label in labels.items()},
    ).to(device)
    train_loader = make_loader(tokenizer, train_split[0], train_split[1], max_length, True, seed, batch_size)
    dev_loader = make_loader(tokenizer, dev_split[0], dev_split[1], max_length, False, batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, WARMUP_STEPS, epochs * len(train_loader))

    history, best_score, best_epoch, best_state = [], None, 0, None
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        scores = evaluate.compute_metrics(dev_split[1], predict(model, dev_loader, device), labels)
        history.append({"epoch": epoch, "train_loss": loss, "validation": scores})
        print(f"epoch {epoch}: train loss {loss:.4f}; validation {SELECTION_METRIC} {scores[SELECTION_METRIC]:.4f}")
        if is_improvement(best_score, scores[SELECTION_METRIC]):
            best_score, best_epoch = scores[SELECTION_METRIC], epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            print(f"early stop: no improvement since epoch {best_epoch}")
            break

    model.load_state_dict(best_state)
    validation = history[best_epoch - 1]["validation"]
    if not limit and validation["accuracy"] <= MIN_VALIDATION_ACCURACY:
        raise RuntimeError(f"{name}: validation accuracy {validation['accuracy']}: check labels and data")
    model.config.seed = seed  # src/evaluate.py reads it back
    out_dir = models_dir / name
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    ordered_train = make_loader(tokenizer, train_split[0], train_split[1], max_length, False, batch_size=batch_size)
    train_scores = evaluate.compute_metrics(train_split[1], predict(model, ordered_train, device), labels)
    runtime = time.perf_counter() - start
    report = {
        "config": {**run, "epochs_run": len(history), "best_epoch": best_epoch},
        "train": train_scores,
        "validation": validation,
        "history": history,
        "runtime_seconds": runtime,
    }
    if dataset != "sentiment":  # four classes: the report carries what always guessing one class scores
        report["majority_baseline"] = evaluate.majority_baseline(train_split[1], dev_split[1], labels)
    tag, log_tag = ("", "") if dataset == "sentiment" else (f"{dataset}_", f"_{dataset}")
    data.write_json(report, Path(results_dir) / f"metrics_{tag}{name}.json")
    log = {**report["config"], "runtime_seconds": runtime}
    data.write_json(log, Path(results_dir) / f"train_transformer_run_log{log_tag}{config.seed_suffix(seed)}.json")
    return report


def main() -> None:
    """Return nothing; fine-tune at one seed, save, and print the selected epoch's scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=config.SEED, choices=config.SEEDS)
    parser.add_argument("--dataset", choices=tuple(config.DATASETS), default="sentiment")
    parser.add_argument("--limit", type=int, help="smoke test on the first N documents; writes under models/smoke/")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="default: cuda when torch sees a GPU")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="ours is the default, 16")
    parser.add_argument("--max-length", type=int, help="default: the rule applied to dataset_summary.json")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    report = train(
        seed=args.seed, dataset=args.dataset, limit=args.limit, device=args.device,
        batch_size=args.batch_size, max_length=args.max_length, epochs=args.epochs,
    )
    print(
        f"best epoch {report['config']['best_epoch']} of {report['config']['epochs_run']}; "
        f"train accuracy {report['train']['accuracy']:.4f}; "
        f"validation accuracy {report['validation']['accuracy']:.4f}, "
        f"macro-F1 {report['validation']['macro_f1']:.4f}; {report['runtime_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
