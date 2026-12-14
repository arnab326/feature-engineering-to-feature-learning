"""Download, load and check the datasets: the sentiment half of counterfactually-augmented-data, and AG News."""

import argparse
import collections
import csv
import difflib
import html
import json
import random
import re
import urllib.request
from pathlib import Path

from src import config

COMMIT = "6f232a1d2a11462a30ce08fb4825b734ab30828e"
BASE_URL = f"https://raw.githubusercontent.com/acmi-lab/counterfactually-augmented-data/{COMMIT}/"
REPO_DIR: Path = config.DATASETS["sentiment"].data_dir
AG_NEWS_REPO = "fancyzhx/ag_news"
AG_NEWS_COMMIT = "eb185aade064a813bc0b7f42de02595523103ca4"
AG_NEWS_DIR: Path = config.DATASETS["ag_news"].data_dir
AG_NEWS_SIZES = {"train": 10_000, "dev": 2_000, "test": 2_000}  # dev comes from the official training rows
AG_NEWS_SOURCE = {"train": "train", "dev": "train", "test": "test"}  # official split each part is drawn from
AG_NEWS_CLEANING = (
    "ours: entities that lost their ampersand (#39; quot; amp; lt; gt;) are restored and decoded, "
    "backslashes become spaces, HTML tags are removed, whitespace is collapsed"
)
SPLITS = ("train", "dev", "test")
VERSIONS = {"original": "orig", "revised": "new"}
FILES = ["LICENSE"] + [
    f"sentiment/{name}"
    for s in SPLITS
    for name in (f"orig/{s}.tsv", f"new/{s}.tsv", f"combined/paired/{s}_paired.tsv")
]
SUMMARY_FILE = "dataset_summary.json"
MIN_SIMILARITY = 0.9  # for originals that are not an exact entry in the paired file
MAX_LENGTHS = (256, 384)
TOKENIZER = "distilbert-base-uncased"
GENRE_WORDS = (
    "action", "animation", "comedy", "documentary", "drama", "fantasy",
    "horror", "musical", "romance", "sci-fi", "thriller", "western",
)

Split = tuple[list[str], list[int], list[int]]
Dataset = dict[tuple[str, str], Split]


def download_raw(repo_dir: Path = REPO_DIR) -> Path:
    """Return the raw data directory, fetching only the files that are missing."""
    for name in FILES:
        target = repo_dir / name
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        urllib.request.urlretrieve(BASE_URL + name, part)
        part.replace(target)
    return repo_dir


def clean(text: str) -> str:
    """Return text with HTML break tags removed and whitespace collapsed."""
    return " ".join(re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE).split())


def _read_rows(path: Path) -> list[list[str]]:
    """Return the data rows of a TSV file, decoding its CSV-style quoting."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    return [row for row in rows[1:] if row]


def _label_id(name: str) -> int:
    """Return the integer label for a raw Sentiment value."""
    return {value: key for key, value in config.LABELS.items()}[name.lower()]


def _similarity(a: str, b: str) -> float:
    """Return the word-level similarity of two texts, from 0 to 1."""
    return difflib.SequenceMatcher(None, clean(a).split(), clean(b).split(), autojunk=False).ratio()


def load_split(split: str, version: str, repo_dir: Path = REPO_DIR) -> Split:
    """Return (cleaned texts, labels, batch ids) for one split and version, sorted by id.

    The unpaired files carry no id. Revised texts match the paired file exactly; each
    original is then matched to the other member of its revision's pair. Where that entry is
    not exact, the original must be close to it or to the revision itself (one upstream pair
    holds an unrelated text in place of the original).
    """
    if split not in SPLITS or version not in VERSIONS:
        raise ValueError(f"unknown split or version: {split!r}, {version!r}")
    sentiment = repo_dir / "sentiment"
    paired = _read_rows(sentiment / "combined" / "paired" / f"{split}_paired.tsv")
    groups: dict[int, list[tuple[str, str]]] = collections.defaultdict(list)
    for label, text, batch_id in paired:
        groups[int(batch_id)].append((label, text))
    by_member = {member: i for i, members in groups.items() for member in members}

    revised = _read_rows(sentiment / "new" / f"{split}.tsv")
    revised_ids = [by_member[(label, text)] for label, text in revised]
    if version == "revised":
        found = [(i, label, text) for i, (label, text) in zip(revised_ids, revised)]
    else:
        partners = {}
        for i, member in zip(revised_ids, revised):
            others = list(groups[i])
            others.remove(tuple(member))
            (partners[i],) = others
        revisions = {i: text for i, (_, text) in zip(revised_ids, revised)}
        found = _match_originals(_read_rows(sentiment / "orig" / f"{split}.tsv"), partners, revisions)
    found.sort()
    return (
        [clean(text) for _, _, text in found],
        [_label_id(label) for _, label, _ in found],
        [i for i, _, _ in found],
    )


def _match_originals(
    rows: list[list[str]], partners: dict[int, tuple[str, str]], revisions: dict[int, str]
) -> list[tuple[int, str, str]]:
    """Return (id, label, text) for every original row, matched one-to-one to a partner."""
    open_ids = {member: i for i, member in partners.items()}
    found, leftovers = [], []
    for label, text in rows:
        if (label, text) in open_ids:
            found.append((open_ids.pop((label, text)), label, text))
        else:
            leftovers.append((label, text))
    for label, text in leftovers:
        scores = [
            (max(_similarity(text, t), _similarity(text, revisions[i])), i, (lab, t))
            for (lab, t), i in open_ids.items()
            if lab == label
        ]
        score, i, member = max(scores, default=(0.0, None, None))
        if score < MIN_SIMILARITY:
            raise ValueError(f"no paired entry for original review: {text[:80]!r}")
        del open_ids[member]
        found.append((i, label, text))
    return found


def inexact_originals(repo_dir: Path = REPO_DIR) -> dict[str, list[int]]:
    """Return, per split, ids whose original text is not an exact paired-file entry."""
    out = {}
    for split in SPLITS:
        paired = _read_rows(repo_dir / "sentiment" / "combined" / "paired" / f"{split}_paired.tsv")
        exact = {text for _, text, _ in paired}
        raw = _read_rows(repo_dir / "sentiment" / "orig" / f"{split}.tsv")
        missing = {clean(text) for _, text in raw if text not in exact}
        texts, _, ids = load_split(split, "original", repo_dir)
        out[split] = [i for i, text in zip(ids, texts) if text in missing]
    return out


def load_all(repo_dir: Path = REPO_DIR) -> Dataset:
    """Return every split and version keyed by (split, version)."""
    return {(s, v): load_split(s, v, repo_dir) for s in SPLITS for v in VERSIONS}


def clean_news(text: str) -> str:
    """Return an AG News text with its broken entities decoded and backslashes and tags removed."""
    text = re.sub(r"&?(#\d+|quot|\b(?:amp|lt|gt));", r"&\1;", text)
    text = html.unescape(text).replace("\\", " ")
    return clean(re.sub(r"<[^<>]*>", " ", text))


def _ag_news_rows(split: str, data_dir: Path, download: bool = False):
    """Return one official AG News split at the pinned revision, from the local cache unless downloading."""
    from datasets import DownloadConfig, load_dataset

    return load_dataset(
        AG_NEWS_REPO, split=split, revision=AG_NEWS_COMMIT, cache_dir=str(data_dir),
        download_config=DownloadConfig(local_files_only=not download),
    )


def download_ag_news(data_dir: Path = AG_NEWS_DIR) -> Path:
    """Return the AG News data directory, fetching the pinned revision if it is not cached."""
    for split in sorted(set(AG_NEWS_SOURCE.values())):
        _ag_news_rows(split, data_dir, download=True)
    return data_dir


def ag_news_ids(split: str, n_rows: int) -> list[int]:
    """Return the sorted row numbers, within its official split, of one AG News part, drawn with SEED.

    Train and dev are one draw from the official training rows, cut in two, so they never share a row.
    """
    sizes = AG_NEWS_SIZES
    if split == "test":
        return sorted(random.Random(config.SEED).sample(range(n_rows), sizes["test"]))
    drawn = random.Random(config.SEED).sample(range(n_rows), sizes["train"] + sizes["dev"])
    return sorted(drawn[: sizes["train"]] if split == "train" else drawn[sizes["train"] :])


def load_ag_news(split: str, data_dir: Path = AG_NEWS_DIR) -> Split:
    """Return (cleaned texts, labels, row ids) of the fixed AG News subset, sorted by id."""
    if split not in AG_NEWS_SIZES:
        raise ValueError(f"unknown split: {split!r}")
    rows = _ag_news_rows(AG_NEWS_SOURCE[split], data_dir)
    ids = ag_news_ids(split, len(rows))
    chosen = rows.select(ids)
    return [clean_news(text) for text in chosen["text"]], list(chosen["label"]), ids


def load_dataset_split(dataset: str, split: str, version: str = "original") -> Split:
    """Return (texts, labels, ids) of one split of any dataset in the registry."""
    config.dataset_config(dataset)
    if dataset == "sentiment":
        return load_split(split, version)
    if version != "original":
        raise ValueError(f"{dataset} has no {version} version")
    return load_ag_news(split)


def load_all_ag_news(data_dir: Path = AG_NEWS_DIR) -> Dataset:
    """Return every AG News part keyed by (split, "original"), like load_all."""
    return {(split, "original"): load_ag_news(split, data_dir) for split in SPLITS}


def assert_ag_news(data: Dataset) -> str:
    """Return a pass message, or raise on a wrong size, unknown label, missing class or shared train/dev row."""
    labels = config.DATASETS["ag_news"].labels
    for split in SPLITS:
        texts, split_labels, ids = data[(split, "original")]
        if not len(texts) == len(split_labels) == len(set(ids)) == AG_NEWS_SIZES[split]:
            raise AssertionError(f"ag_news {split}: expected {AG_NEWS_SIZES[split]} distinct rows")
        if set(split_labels) != set(labels):
            raise AssertionError(f"ag_news {split}: labels {sorted(set(split_labels))} are not {sorted(labels)}")
    if set(data[("train", "original")][2]) & set(data[("dev", "original")][2]):
        raise AssertionError("ag_news: train and dev share rows")
    return "ag_news passed: subset sizes and labels as expected, train and dev share no row"


def summarise_ag_news(data: Dataset) -> dict:
    """Return the counts, lengths and duplicates of the AG News subset."""
    labels = config.DATASETS["ag_news"].labels
    parts = {split: data[(split, "original")] for split in SPLITS}
    counts = {}
    for split, (_, split_labels, _) in parts.items():
        by_class = {name: split_labels.count(key) for key, name in labels.items()}
        counts[split] = {"original": {**by_class, "total": len(split_labels),
                                      "majority_share": max(by_class.values()) / len(split_labels)}}
    texts = {split: set(part[0]) for split, part in parts.items()}
    return {
        "seed": config.SEED,
        "source": AG_NEWS_REPO,
        "source_commit": AG_NEWS_COMMIT,
        "tokenizer": TOKENIZER,
        "subset_rule": (
            "rows drawn with random.Random(SEED): train and dev from the official training split, "
            "without overlap; test from the official test split"
        ),
        "cleaning": AG_NEWS_CLEANING,
        "counts": counts,
        "lengths": lengths_by_split(data),
        "duplicates": {
            "within": {split: len(part[0]) - len(texts[split]) for split, part in parts.items()},
            "between": {f"{a} & {b}": len(texts[a] & texts[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))},
        },
        "assertions": [assert_ag_news(data)],
    }


def record_ag_news_summary(section: dict, name: str = SUMMARY_FILE) -> Path:
    """Return the summary path after setting its "ag_news" key, leaving every other key as it was."""
    path = config.RESULTS_DIR / name
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return write_json({**summary, "ag_news": section}, name)


def recorded_ag_news_summary(name: str = SUMMARY_FILE) -> dict:
    """Return {"ag_news": ...} as already recorded in the summary, or {} when there is none."""
    path = config.RESULTS_DIR / name
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {key: summary[key] for key in ("ag_news",) if key in summary}


def assert_pairing(data: Dataset | None = None) -> str:
    """Return a pass message, or raise if a revision lacks one original in its split."""
    data = data if data is not None else load_all()
    total = 0
    for split in SPLITS:
        _, original_labels, original_ids = data[(split, "original")]
        _, revised_labels, revised_ids = data[(split, "revised")]
        originals = dict(zip(original_ids, original_labels))
        if len(originals) != len(original_ids) or len(set(revised_ids)) != len(revised_ids):
            raise AssertionError(f"{split}: an id appears twice within one version")
        if set(originals) != set(revised_ids):
            raise AssertionError(f"{split}: originals and revisions do not cover the same ids")
        if any(originals[i] == label for i, label in zip(revised_ids, revised_labels)):
            raise AssertionError(f"{split}: a revision has the same label as its original")
        total += len(revised_ids)
    return f"pairing passed: {total} revisions, each with one opposite-label original"


def assert_no_leakage(data: Dataset | None = None) -> str:
    """Return a pass message, or raise if ids differ between test sets or cross splits."""
    data = data if data is not None else load_all()
    if set(data[("test", "original")][2]) != set(data[("test", "revised")][2]):
        raise AssertionError("revised-test ids differ from original-test ids")
    ids = {s: set(data[(s, "original")][2]) | set(data[(s, "revised")][2]) for s in SPLITS}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if ids[a] & ids[b]:
            raise AssertionError(f"{len(ids[a] & ids[b])} ids appear in both {a} and {b}")
    return "leakage passed: test ids match across versions, no id is in two splits"


def class_counts(data: Dataset) -> dict:
    """Return document counts per split, version and class."""
    out: dict = {}
    for (split, version), (_, labels, _) in data.items():
        counts = {name: labels.count(key) for key, name in config.LABELS.items()}
        out.setdefault(split, {})[version] = {
            **counts,
            "total": len(labels),
            "majority_share": max(counts.values()) / len(labels),
        }
    return out


def balance_note(counts: dict) -> str:
    """Return a sentence on whether accuracy is a fair headline metric."""
    worst = max(c["majority_share"] for versions in counts.values() for c in versions.values())
    verdict = "a fair" if worst <= 0.55 else "not a fair"
    return (
        f"The largest majority-class share in any split is {worst:.1%}, so always guessing one "
        f"class would score about that; accuracy is {verdict} headline metric."
    )


def length_stats(lengths: list[int]) -> dict:
    """Return the median, 90th percentile and maximum of a list of lengths."""
    import numpy as np

    return {
        "median": float(np.median(lengths)),
        "p90": float(np.percentile(lengths, 90)),
        "max": int(max(lengths)),
    }


def truncation_percent(token_lengths: list[int], max_length: int) -> float:
    """Return the percentage of documents longer than max_length tokens."""
    return 100 * sum(n > max_length for n in token_lengths) / len(token_lengths)


def token_lengths(texts: list[str]) -> list[int]:
    """Return DistilBERT token counts per text, including special tokens."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    return [len(ids) for ids in tokenizer(texts, truncation=False, verbose=False)["input_ids"]]


def lengths_by_split(data: Dataset) -> dict:
    """Return word and token length statistics and truncation rates per split and version."""
    out: dict = {}
    for (split, version), (texts, _, _) in data.items():
        tokens = token_lengths(texts)
        out.setdefault(split, {})[version] = {
            "words": length_stats([len(t.split()) for t in texts]),
            "tokens": length_stats(tokens),
            "truncated_percent": {str(m): truncation_percent(tokens, m) for m in MAX_LENGTHS},
        }
    return out


def length_histogram(data: Dataset, path: Path = config.RESULTS_DIR / "length_histogram.png"):
    """Return a histogram figure of training-split token lengths, also saved to path."""
    import matplotlib.pyplot as plt

    lengths = token_lengths(data[("train", "original")][0] + data[("train", "revised")][0])
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.hist(lengths, bins=50)
    for max_length in MAX_LENGTHS:
        axis.axvline(max_length, color="black", linestyle="--", linewidth=1)
        axis.text(max_length, axis.get_ylim()[1] * 0.95, f" {max_length}")
    axis.set_xlabel("DistilBERT tokens per review")
    axis.set_ylabel("reviews")
    axis.set_title("Training split, original and revised")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return figure


def duplicate_checks(data: Dataset) -> dict:
    """Return counts of exact duplicate cleaned texts within and between parts."""
    sets = {f"{s}/{v}": set(data[(s, v)][0]) for s, v in data}
    within = {f"{s}/{v}": len(t) - len(set(t)) for (s, v), (t, _, _) in data.items()}
    names = sorted(sets)
    between = {
        f"{a} & {b}": len(sets[a] & sets[b])
        for index, a in enumerate(names)
        for b in names[index + 1 :]
        if sets[a] & sets[b]
    }
    unchanged = {split: unchanged_ids(data, split) for split in SPLITS}
    return {"within": within, "between": between, "unchanged_revision_ids": unchanged}


def genre_counts(data: Dataset) -> dict:
    """Return, per training version and class, how many reviews contain each genre word."""
    out: dict = {}
    for version in VERSIONS:
        texts, labels, _ = data[("train", version)]
        for key, name in config.LABELS.items():
            docs = [t.lower() for t, label in zip(texts, labels) if label == key]
            out.setdefault(version, {})[name] = {
                word: sum(bool(re.search(rf"\b{word}\b", d)) for d in docs) for word in GENRE_WORDS
            }
    return out


def mark_differences(original: str, revised: str) -> tuple[str, str]:
    """Return both texts as HTML with the words that differ highlighted."""
    a, b = original.split(), revised.split()
    left, right = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        for side, words, colour in ((left, a[i1:i2], "#ffc9c9"), (right, b[j1:j2], "#b2f2bb")):
            piece = html.escape(" ".join(words))
            if piece and tag != "equal":
                piece = f'<mark style="background:{colour};color:black">{piece}</mark>'
            side.append(piece)
    return " ".join(filter(None, left)), " ".join(filter(None, right))


class Table:
    """An HTML table that a notebook renders."""

    def __init__(self, markup: str) -> None:
        """Return nothing; store the markup."""
        self.markup = markup

    def _repr_html_(self) -> str:
        """Return the stored markup."""
        return self.markup


def pair_table(data: Dataset, n: int = 10, split: str = "train") -> Table:
    """Return a side-by-side table of n seeded original/revised pairs."""
    original_texts, original_labels, ids = data[(split, "original")]
    revised_texts, revised_labels, _ = data[(split, "revised")]
    rows = []
    for k in sorted(random.Random(config.SEED).sample(range(len(ids)), n)):
        left, right = mark_differences(original_texts[k], revised_texts[k])
        rows.append(
            f"<tr><td style='text-align:left;vertical-align:top'>{ids[k]}</td>"
            f"<td style='text-align:left;vertical-align:top'><b>{config.LABELS[original_labels[k]]}</b><br>{left}</td>"
            f"<td style='text-align:left;vertical-align:top'><b>{config.LABELS[revised_labels[k]]}</b><br>{right}</td></tr>"
        )
    return Table(f"<table><tr><th>id</th><th>original</th><th>revised</th></tr>{''.join(rows)}</table>")


def summarise(data: Dataset) -> dict:
    """Return every number the data notebook reports."""
    counts = class_counts(data)
    return {
        "seed": config.SEED,
        "source_commit": COMMIT,
        "tokenizer": TOKENIZER,
        "counts": counts,
        "balance_note": balance_note(counts),
        "lengths": lengths_by_split(data),
        "duplicates": duplicate_checks(data),
        "inexact_original_ids": inexact_originals(),
        "assertions": [assert_pairing(data), assert_no_leakage(data)],
        "genre_words_train": genre_counts(data),
        **recorded_ag_news_summary(),  # rewriting the sentiment summary must not drop AG News
    }


N_EXPLAINED_PER_LABEL = 10  # E6: 20 fixed test documents, balanced by label
SELECTION_FILE = "e6_documents.json"


def unchanged_ids(data: Dataset, split: str) -> list[int]:
    """Return ids in one split whose revision is identical to its original."""
    originals = dict(zip(data[(split, "original")][2], data[(split, "original")][0]))
    texts, _, ids = data[(split, "revised")]
    return [i for i, text in zip(ids, texts) if originals[i] == text]


def select_documents(data: Dataset, n_per_label: int = N_EXPLAINED_PER_LABEL, seed: int = config.SEED) -> list[int]:
    """Return sorted test ids drawn per label with a seeded RNG; uses labels and texts only, never a model.

    Pairs whose revision equals the original are left out, since they carry no human edit to
    compare an explanation against.
    """
    _, labels, ids = data[("test", "original")]
    excluded = set(unchanged_ids(data, "test"))
    rng = random.Random(seed)
    chosen = []
    for label in sorted(config.LABELS):
        pool = sorted(i for i, y in zip(ids, labels) if y == label and i not in excluded)
        if len(pool) < n_per_label:
            raise ValueError(f"only {len(pool)} {config.LABELS[label]} test documents, need {n_per_label}")
        chosen.extend(rng.sample(pool, n_per_label))
    return sorted(chosen)


def selected_documents(data: Dataset, ids: list[int]) -> list[dict]:
    """Return the original and revised text and label of each chosen test id."""
    original = {i: (t, y) for t, y, i in zip(*data[("test", "original")])}
    revised = {i: (t, y) for t, y, i in zip(*data[("test", "revised")])}
    return [
        {
            "id": i,
            "label": original[i][1],
            "label_name": config.LABELS[original[i][1]],
            "revised_label": revised[i][1],
            "original": original[i][0],
            "revised": revised[i][0],
        }
        for i in ids
    ]


def write_selection(data: Dataset) -> dict:
    """Return the run log of the E6 selection, after writing the chosen documents under results/."""
    ids = select_documents(data)
    rule = (
        f"from test/original, excluding pairs whose revision equals the original, draw "
        f"{N_EXPLAINED_PER_LABEL} ids per label with random.Random(SEED), labels in order "
        f"{sorted(config.LABELS)}, each pool sorted by id; no model output is used"
    )
    content = {
        "seed": config.SEED,
        "rule": rule,
        "excluded_unchanged_ids": unchanged_ids(data, "test"),
        "ids": ids,
        "documents": selected_documents(data, ids),
    }
    path = write_json(content, SELECTION_FILE)
    return {"seed": config.SEED, "rule": rule, "ids": ids, "output": path.relative_to(config.ROOT).as_posix()}


def load_selection(path: Path = config.RESULTS_DIR / SELECTION_FILE) -> list[dict]:
    """Return the chosen E6 documents as written by write_selection."""
    return json.loads(path.read_text(encoding="utf-8"))["documents"]


def show(content: object) -> None:
    """Return nothing; print content as indented JSON."""
    print(json.dumps(content, indent=2))


def write_json(content: dict, name: str) -> Path:
    """Return the path of content written as JSON under results/."""
    path = config.RESULTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def main_ag_news(download: bool, check: bool) -> None:
    """Return nothing; download and/or check AG News, recording its counts and its own run log."""
    config.set_seeds()
    run = {"dataset": "ag_news", "seed": config.SEED, "source_commit": AG_NEWS_COMMIT,
           "subset_sizes": AG_NEWS_SIZES, "download": download, "check": check}
    print("config:", json.dumps(run))
    if download:
        download_ag_news()
        print("raw files present:", config.display_path(AG_NEWS_DIR))
    if check:
        summary = summarise_ag_news(load_all_ag_news())
        run["split_sizes"] = {split: c["original"]["total"] for split, c in summary["counts"].items()}
        run["assertions"] = summary["assertions"]
        print("counts:", json.dumps(summary["counts"]))
        print("duplicates:", json.dumps(summary["duplicates"]))
        print("\n".join(run["assertions"]))
        record_ag_news_summary(summary)
    write_json(run, "data_run_log_ag_news.json")


def main() -> None:
    """Return nothing; run the --download, --check and --select commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(config.DATASETS), default="sentiment")
    parser.add_argument("--download", action="store_true", help="fetch missing raw files")
    parser.add_argument("--check", action="store_true", help="run pairing and leakage assertions")
    parser.add_argument("--select", action="store_true", help="choose the 20 E6 test documents")
    args = parser.parse_args()
    if not (args.download or args.check or args.select):
        parser.error("pass --download, --check and/or --select")
    if args.dataset == "ag_news":
        if args.select:
            parser.error("--select chooses the E6 sentiment documents only")
        main_ag_news(args.download, args.check)
        return
    if args.select:
        config.set_seeds()
        log = write_selection(load_all())
        print("config:", json.dumps({k: log[k] for k in ("seed", "rule")}))
        print("selected ids:", log["ids"], "->", log["output"])
        write_json(log, "select_documents_run_log.json")
        if not (args.download or args.check):
            return

    config.set_seeds()
    run = {"seed": config.SEED, "source_commit": COMMIT, "download": args.download, "check": args.check}
    print("config:", json.dumps(run))
    if args.download:
        download_raw()
        print(f"raw files present: {len(FILES)}")
    if args.check:
        data = load_all()
        run["split_sizes"] = {f"{s}/{v}": len(data[(s, v)][0]) for s, v in data}
        print("split sizes:", json.dumps(run["split_sizes"]))
        run["assertions"] = [assert_pairing(data), assert_no_leakage(data)]
        print("\n".join(run["assertions"]))
        run["inexact_original_ids"] = inexact_originals()
        print("originals not exact in the paired file:", json.dumps(run["inexact_original_ids"]))
    write_json(run, "data_run_log.json")


if __name__ == "__main__":
    main()
