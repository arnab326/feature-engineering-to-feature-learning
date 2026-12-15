"""F6, F7: TopK sparse autoencoder and a simplified ClassifSAE on cached [CLS] vectors.

A simplified adaptation of Le Bail et al. (2026), not an exact reproduction. The vectors are the
fine-tuned model's last hidden state at [CLS] (the layer before its classification head), scaled by
one factor so that the training mean of ||h|| is sqrt(d). The transformer is loaded once to cache
them with the classifier's predicted labels; training reads only the cache. Gold labels are never
read.

    z     = ReLU(TopK(W_enc h + b_enc))          K largest of M pre-activations kept
    h_hat = W_dec z + b_dec                      decoder columns of unit norm
    loss  = recon_weight * (recon + aux_weight * aux) + lambda_cls * cls + sparse_weight * sparse

- recon: squared error over the squared deviation from the batch mean.
- aux: the auxiliary dead-latent loss of Gao et al. (2024), in both models.
- cls: cross-entropy of a linear layer on the first 20 latents against the PREDICTED label.
- sparse: with batch size B, each latent keeps its floor(gamma * B) largest activations free and the
  others are penalised, over all M latents. Averaged over the batch (ours; the paper sums).

--model topk sets the cls and sparse weights to zero and is the baseline. K, M, gamma, every loss
weight, the optimiser settings and the epoch count are OUR choices. No concept analysis happens
here. A latent is dead if it is zero on every training document. The run stops, without trying other
settings, if the loss is not finite or ends higher than it began, or if more than half the latents
are dead.
"""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import config, data
from src.explain_transformer import check_device

MODELS = ("topk", "classifsae")
SPLITS = ("train", "test")
N_CLASS_LATENTS = 20
CACHE_BATCH_SIZE = 32
EVAL_CHUNK = 2048


@dataclass(frozen=True)
class Settings:
    """One training run. Every value is our choice."""

    model: str = "classifsae"
    k: int = 10
    m: int = 768
    gamma: float = 0.1
    recon_weight: float = 0.01
    lambda_cls: float = 1.0
    sparse_weight: float = 0.01
    aux_weight: float = 1 / 32
    aux_k: int = 384
    dead_after: int = 10_000  # documents without firing before the auxiliary loss treats a latent as dead
    lr: float = 5e-5
    final_lr_ratio: float = 0.01
    batch_size: int = 500
    epochs: int = 1000
    seed: int = config.SEED

    def __post_init__(self) -> None:
        """Return nothing; raise on settings that cannot be trained."""
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}; choose from {MODELS}")
        if not (0 < self.k <= self.m and self.m >= N_CLASS_LATENTS):
            raise ValueError(f"need 0 < K <= M and M >= {N_CLASS_LATENTS}, got K={self.k}, M={self.m}")
        if not 0 < self.gamma <= 1:
            raise ValueError(f"gamma is a rate in (0, 1], got {self.gamma}")
        if min(self.batch_size, self.epochs, self.aux_k) < 1:
            raise ValueError("batch size, epochs and aux K must be at least 1")
        if min(self.recon_weight, self.lambda_cls, self.sparse_weight, self.aux_weight) < 0:
            raise ValueError("loss weights cannot be negative")

    def weights(self) -> tuple[float, float]:
        """Return the (classification, sparsity) weights in force: zero for the TopK baseline."""
        return (0.0, 0.0) if self.model == "topk" else (self.lambda_cls, self.sparse_weight)


class TopKSAE(nn.Module):
    """TopK autoencoder with a linear classifier on its first N_CLASS_LATENTS latents."""

    def __init__(self, d: int, m: int, k: int, n_classes: int) -> None:
        """Return nothing; initialise a random unit-norm decoder and tie the encoder to it."""
        super().__init__()
        self.k = k
        decoder = torch.randn(d, m)
        decoder /= decoder.norm(dim=0, keepdim=True)
        self.w_dec = nn.Parameter(decoder)
        self.w_enc = nn.Parameter(decoder.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.head = nn.Linear(N_CLASS_LATENTS, n_classes)

    @torch.no_grad()
    def centre_on(self, mean: torch.Tensor) -> None:
        """Return nothing; start the decoder bias at the training mean and subtract it in the encoder."""
        self.b_dec.copy_(mean)
        self.b_enc.copy_(-(self.w_enc @ mean))

    def pre_activations(self, h: torch.Tensor) -> torch.Tensor:
        """Return the M linear encoder values of each vector, before TopK."""
        return h @ self.w_enc.T + self.b_enc

    def sparse_code(self, pre: torch.Tensor) -> torch.Tensor:
        """Return z: the K largest pre-activations of each row, made non-negative, zero elsewhere."""
        top = pre.topk(self.k, dim=1)
        return torch.zeros_like(pre).scatter(1, top.indices, top.values.relu())

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Return the reconstruction of each row of z."""
        return z @ self.w_dec.T + self.b_dec

    def classify(self, z: torch.Tensor) -> torch.Tensor:
        """Return class logits read from the first N_CLASS_LATENTS latents only."""
        return self.head(z[:, :N_CLASS_LATENTS])

    @torch.no_grad()
    def normalise_decoder(self) -> None:
        """Return nothing; rescale every decoder column to unit norm."""
        self.w_dec /= self.w_dec.norm(dim=0, keepdim=True).clamp_min(1e-8)


def scale_factor(cls: np.ndarray) -> float:
    """Return the factor that makes the mean norm of the rows of cls equal sqrt(d)."""
    mean_norm = float(np.linalg.norm(cls, axis=1).mean())
    if not mean_norm > 0:
        raise ValueError("the [CLS] vectors have no length to scale")
    return math.sqrt(cls.shape[1]) / mean_norm


def normalised_error(target: torch.Tensor, estimate: torch.Tensor) -> torch.Tensor:
    """Return the squared error of estimate over the squared deviation of target from its mean."""
    spread = ((target - target.mean(dim=0)) ** 2).sum()
    return ((target - estimate) ** 2).sum() / spread.clamp_min(1e-12)


def sparsity_loss(z: torch.Tensor, gamma: float) -> torch.Tensor:
    """Return the activation outside each latent's floor(gamma * B) largest, averaged over the batch."""
    batch = z.shape[0]
    allowed = math.floor(gamma * batch)
    excess = z.sum(dim=0) - z.topk(allowed, dim=0).values.sum(dim=0)
    return excess.sum() / batch


def auxiliary_loss(sae: TopKSAE, pre: torch.Tensor, residual: torch.Tensor, dead: torch.Tensor, aux_k: int) -> torch.Tensor:
    """Return how badly the dead latents alone reconstruct the residual; zero when none is dead."""
    n_dead = int(dead.sum())
    if n_dead == 0:
        return pre.new_zeros(())
    top = pre.masked_fill(~dead, -torch.inf).topk(min(aux_k, n_dead), dim=1)
    z = torch.zeros_like(pre).scatter(1, top.indices, top.values)  # no ReLU, so every chosen latent gets a gradient
    return normalised_error(residual, z @ sae.w_dec.T)


def batch_losses(
    sae: TopKSAE, h: torch.Tensor, predicted: torch.Tensor, dead: torch.Tensor, settings: Settings
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """Return (total loss, its unweighted parts, z) for one batch."""
    pre = sae.pre_activations(h)
    z = sae.sparse_code(pre)
    reconstruction = sae.decode(z)
    lambda_cls, sparse_weight = settings.weights()
    parts = {
        "recon": normalised_error(h, reconstruction),
        "aux": auxiliary_loss(sae, pre, (h - reconstruction).detach(), dead, settings.aux_k),
        # the classifier's PREDICTED label, never the gold one: the concepts must explain what the
        # model does, including its mistakes, not how to solve the task
        "cls": nn.functional.cross_entropy(sae.classify(z), predicted),
        "sparse": sparsity_loss(z, settings.gamma),
    }
    total = (
        settings.recon_weight * (parts["recon"] + settings.aux_weight * parts["aux"])
        + lambda_cls * parts["cls"]
        + sparse_weight * parts["sparse"]
    )
    return total, parts, z


def train_sae(
    h: torch.Tensor, predicted: torch.Tensor, n_classes: int, settings: Settings, device: str = "cpu"
) -> tuple[TopKSAE, list[dict], str | None]:
    """Return (autoencoder, mean losses per epoch, None or why training stopped early)."""
    config.set_seeds(settings.seed)
    h, predicted = h.to(device), predicted.to(device)
    sae = TopKSAE(h.shape[1], settings.m, settings.k, n_classes).to(device)
    sae.centre_on(h.mean(dim=0))
    optimiser = torch.optim.Adam(sae.parameters(), lr=settings.lr)
    steps = settings.epochs * math.ceil(len(h) / settings.batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=settings.lr * settings.final_lr_ratio)
    order = torch.Generator().manual_seed(settings.seed)
    silent = torch.zeros(settings.m, dtype=torch.long, device=device)  # documents since each latent fired
    history: list[dict] = []
    for epoch in range(1, settings.epochs + 1):
        sums: dict[str, float] = {}
        seen = 0
        for batch in torch.randperm(len(h), generator=order).split(settings.batch_size):
            if len(batch) < 2:  # one document has no spread to normalise the reconstruction error by
                continue
            seen += len(batch)
            total, parts, z = batch_losses(sae, h[batch], predicted[batch], silent >= settings.dead_after, settings)
            if not torch.isfinite(total):
                return sae, history, f"the loss is not finite in epoch {epoch}"
            optimiser.zero_grad()
            total.backward()
            optimiser.step()
            schedule.step()
            sae.normalise_decoder()
            silent = torch.where((z > 0).any(dim=0), 0, silent + len(batch))
            for name, value in {"total": total, **parts}.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach()) * len(batch)
        history.append({"epoch": epoch, **{name: value / seen for name, value in sums.items()}})
        if epoch == 1 or epoch % 100 == 0 or epoch == settings.epochs:
            print(f"epoch {epoch}: " + ", ".join(f"{n} {v:.4f}" for n, v in history[-1].items() if n != "epoch"))
    rose = [n for n in ("total", "recon") if history[-1][n] > history[0][n]]
    return sae, history, f"the {' and '.join(rose)} loss ended higher than it began" if rose else None


@torch.no_grad()
def training_statistics(sae: TopKSAE, h: torch.Tensor, predicted: torch.Tensor, settings: Settings) -> dict:
    """Return dead latents, reconstruction error and label agreement on the training vectors, with baselines."""
    h = h.to(sae.w_dec.device)
    z = torch.cat([sae.sparse_code(sae.pre_activations(chunk)) for chunk in h.split(EVAL_CHUNK)])
    fired = (z > 0).any(dim=0)
    dead = int((~fired).sum())
    stats = {
        "n_documents": len(h),
        "dead_latents": dead,
        "dead_fraction": dead / settings.m,
        "dead_in_classification_latents": int((~fired[:N_CLASS_LATENTS]).sum()),
        "mean_active_latents": float((z > 0).sum(dim=1).float().mean()),
        "fraction_variance_unexplained": float(normalised_error(h, sae.decode(z))),
        "fraction_variance_unexplained_baseline": 1.0,  # always predicting the training mean
        "label_agreement": None,
        "label_agreement_baseline": None,
    }
    if settings.weights()[0] > 0:  # without the classification loss the linear layer is never trained
        agree = sae.classify(z).argmax(dim=1).cpu() == predicted.cpu()
        stats["label_agreement"] = float(agree.float().mean())
        stats["label_agreement_baseline"] = float(predicted.cpu().bincount().max()) / len(predicted)
    return stats


@torch.no_grad()
def extract(model, tokenizer, texts: list[str], max_length: int, batch_size: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (unscaled [CLS] vectors of the last layer, predicted labels) of the texts, in order."""
    vectors, labels = [], []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size], truncation=True, max_length=max_length, padding=True, return_tensors="pt"
        ).to(device)
        output = model(**batch, output_hidden_states=True)
        vectors.append(output.hidden_states[-1][:, 0].cpu().numpy().astype(np.float32))
        labels.append(output.logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(vectors), np.concatenate(labels)


def weights_hash(dataset: str) -> str | None:
    """Return the SHA-256 of the fine-tuned model's weights, or None when they are not on this machine."""
    entry = config.dataset_config(dataset)
    path = entry.models_dir / entry.transformer_name / "model.safetensors"
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cache_path(dataset: str, split: str, limit: int | None) -> Path:
    """Return the .npz file caching one split's vectors."""
    tag = f"_limit{limit}" if limit else ""
    return config.dataset_config(dataset).models_dir / "sae_cache" / f"{split}{tag}.npz"


def read_cache(dataset: str, ids: dict[str, list[int]], max_length: int | None, limit: int | None) -> dict | None:
    """Return the cached splits if they hold these documents from the present model, else None."""
    paths = {split: cache_path(dataset, split, limit) for split in SPLITS}
    if not all(path.is_file() for path in paths.values()):
        return None
    cache = {split: dict(np.load(path)) for split, path in paths.items()}
    present = weights_hash(dataset)
    for split, stored in cache.items():
        if stored["ids"].tolist() != ids[split] or (max_length and int(stored["max_length"]) != max_length):
            return None
        if present and str(stored["weights_sha256"]) != present:
            return None
    return cache


def build_cache(
    dataset: str, documents: dict[str, tuple[list[str], list[int]]], max_length: int | None, batch_size: int,
    device: str, limit: int | None,
) -> dict:
    """Return the cached splits after extracting them, scaled by the factor fitted on train alone."""
    model, tokenizer = config.load_transformer(dataset, device=device)
    length = max_length or tokenizer.model_max_length
    raw = {split: extract(model, tokenizer, documents[split][0], length, batch_size, device) for split in SPLITS}
    scale = scale_factor(raw["train"][0])
    cache = {}
    for split, (vectors, predicted) in raw.items():
        cache[split] = {
            "h": vectors * np.float32(scale), "predicted": predicted, "ids": np.array(documents[split][1]),
            "scale": np.array(scale), "max_length": np.array(length), "weights_sha256": np.array(weights_hash(dataset) or ""),
        }
        path = cache_path(dataset, split, limit)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **cache[split])
    return cache


def load_documents(dataset: str, limit: int | None) -> dict[str, tuple[list[str], list[int]]]:
    """Return {split: (texts, ids)} of train and test; the gold labels are dropped here."""
    documents = {}
    for split in SPLITS:
        texts, _, ids = data.load_dataset_split(dataset, split)
        documents[split] = (texts[:limit], ids[:limit])
    return documents


def cached_vectors(
    dataset: str, max_length: int | None, batch_size: int, device: str, limit: int | None, recache: bool
) -> dict:
    """Return the cached train and test vectors, computing them only when the cache does not match."""
    documents = load_documents(dataset, limit)
    cache = None if recache else read_cache(dataset, {s: d[1] for s, d in documents.items()}, max_length, limit)
    if cache is not None:
        print("read cached [CLS] vectors; no language model loaded")
        return cache
    return build_cache(dataset, documents, max_length, batch_size, device, limit)


def output_name(model: str, dataset: str, seed: int, limit: int | None) -> str:
    """Return the stem of a run's files; ag_news at SEED over all documents is just the model name."""
    tag = "" if dataset == "ag_news" else f"_{dataset}"
    return f"{model}{tag}{config.seed_suffix(seed)}" + (f"_limit{limit}" if limit else "")


def save_sae(sae: TopKSAE, settings: Settings, scale: float, path: Path) -> Path:
    """Return the path of the saved weights, settings and scale factor of one autoencoder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu() for name, value in sae.state_dict().items()}
    torch.save({"state_dict": state, "settings": asdict(settings), "scale": scale}, path)
    return path


def run_one(cache: dict, dataset: str, settings: Settings, device: str, limit: int | None) -> dict:
    """Return the record of one training run; its weights are saved only if the run is usable."""
    h = torch.from_numpy(cache["train"]["h"])
    predicted = torch.from_numpy(cache["train"]["predicted"]).long()
    n_classes = len(config.dataset_config(dataset).labels)
    sae, history, stopped = train_sae(h, predicted, n_classes, settings, device)
    stats = training_statistics(sae, h, predicted, settings)
    print(f"DEAD LATENTS: {stats['dead_latents']} of {settings.m}")
    if stopped is None and stats["dead_latents"] > settings.m / 2:
        stopped = f"{stats['dead_latents']} of {settings.m} latents are dead, more than half"
    record = {
        "settings": asdict(settings),
        "cls_weight_used": settings.weights()[0],
        "sparse_weight_used": settings.weights()[1],
        "status": "stopped" if stopped else "ok",
        "stop_reason": stopped,
        **stats,
        "first_epoch": history[0] if history else None,
        "last_epoch": history[-1] if history else None,
        "weights": None,
    }
    if stopped is None:
        suffix = f"_lambda{settings.lambda_cls:g}" if settings.model == "classifsae" else ""
        name = output_name(settings.model, dataset, settings.seed, limit) + suffix + ".pt"
        path = save_sae(sae, settings, float(cache["train"]["scale"]), config.dataset_config(dataset).models_dir / "sae" / name)
        record["weights"] = config.display_path(path)
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Return the command-line arguments."""
    default = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--dataset", choices=tuple(config.DATASETS), default="ag_news")
    parser.add_argument("--k", type=int, default=default.k, help="latents kept per document (our choice)")
    parser.add_argument("--m", type=int, default=default.m, help="latents in total (our choice)")
    parser.add_argument("--gamma", type=float, default=default.gamma, help="target activation rate (our choice)")
    parser.add_argument("--recon-weight", type=float, default=default.recon_weight)
    parser.add_argument("--lambda-cls", type=float, nargs="+", default=[default.lambda_cls],
                        help="classification weight; several values give a sensitivity run, e.g. 0.1 1 10")
    parser.add_argument("--sparse-weight", type=float, default=default.sparse_weight)
    parser.add_argument("--aux-weight", type=float, default=default.aux_weight)
    parser.add_argument("--aux-k", type=int, default=default.aux_k)
    parser.add_argument("--dead-after", type=int, default=default.dead_after)
    parser.add_argument("--lr", type=float, default=default.lr)
    parser.add_argument("--batch-size", type=int, default=default.batch_size, help="SAE training batch")
    parser.add_argument("--epochs", type=int, default=default.epochs)
    parser.add_argument("--seed", type=int, default=default.seed, help="SAE training seed; the transformer stays at SEED")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-batch-size", type=int, default=CACHE_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, help="default: the tokeniser's model_max_length")
    parser.add_argument("--limit", type=int, help="first N documents of each split; files get a _limit suffix")
    parser.add_argument("--recache", action="store_true")
    return parser.parse_args(argv)


def settings_list(args: argparse.Namespace) -> list[Settings]:
    """Return one Settings per run: one per classification weight, or a single TopK baseline."""
    shared = {name: getattr(args, name) for name in (
        "model", "k", "m", "gamma", "recon_weight", "sparse_weight", "aux_weight", "aux_k",
        "dead_after", "lr", "batch_size", "epochs", "seed")}
    values = args.lambda_cls if args.model == "classifsae" else args.lambda_cls[:1]
    return [Settings(lambda_cls=value, **shared) for value in values]


def main(argv: list[str] | None = None) -> None:
    """Return nothing; train on the cached vectors, write results and run log, exit 1 if a run stopped."""
    args = parse_args(argv)
    start = time.perf_counter()
    runs_to_do = settings_list(args)
    device = check_device(args.device)
    config.set_seeds(args.seed)
    name = output_name(args.model, args.dataset, args.seed, args.limit)
    log = {
        "dataset": args.dataset,
        "device": device,
        "limit": args.limit,
        "our_choices": [asdict(settings) for settings in runs_to_do],
        "scaling": "mean ||h|| over train = sqrt(d); the same factor on test",
        "labels": "the fine-tuned classifier's predictions, never gold",
    }
    print("config:", json.dumps(log))
    cache = cached_vectors(args.dataset, args.max_length, args.cache_batch_size, device, args.limit, args.recache)
    log["split_sizes"] = {split: len(cache[split]["ids"]) for split in SPLITS}
    records = []
    for settings in runs_to_do:
        records.append(run_one(cache, args.dataset, settings, device, args.limit))
        if records[-1]["status"] == "stopped":
            break  # no further values are tried after a failed run
    content = {
        "model": args.model,
        "dataset": args.dataset,
        "adaptation": "simplified adaptation of Le Bail et al. (2026); every setting here is our choice",
        "data_used": "train only",
        "d": int(cache["train"]["h"].shape[1]),
        "scale": float(cache["train"]["scale"]),
        "runs": records,
    }
    path = data.write_json(content, f"sae_training_{name}.json")
    log["runtime_seconds"] = round(time.perf_counter() - start, 1)
    data.write_json(log, f"sae_training_{name}_run_log.json")
    print("wrote:", f"results/{path.name}", f"in {log['runtime_seconds']}s")
    if records[-1]["status"] == "stopped":
        raise SystemExit(f"STOPPED: {records[-1]['stop_reason']}. No other settings were tried.")


if __name__ == "__main__":
    main()
