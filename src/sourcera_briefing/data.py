"""Dataset loading utilities for 10kGNAD and LLM-AggreFact (AggreFact-CNN)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset

from sourcera_briefing.config import Settings, get_settings
from sourcera_briefing.schemas import Article


@dataclass
class GnadSplits:
    """Train and test splits of community-datasets/gnad10 plus label names."""

    train_texts: list[str]
    train_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]
    label_names: list[str]


def load_gnad10_raw() -> DatasetDict:
    """Load community-datasets/gnad10 directly via Hugging Face datasets."""
    return load_dataset("community-datasets/gnad10")


CANONICAL_GNAD10_LABELS = [
    "Web",
    "Panorama",
    "International",
    "Wirtschaft",
    "Sport",
    "Inland",
    "Etat",
    "Wissenschaft",
    "Kultur",
]


def load_gnad10_splits(settings: Settings | None = None) -> GnadSplits:
    """Return clean train/test splits and canonical label names for Part 1.

    Uses the local archive cache when available so offline runs/tests never need network.
    """
    settings = settings or get_settings()
    cache_path = settings.data_cache_dir / "gnad10_archive.jsonl"
    if cache_path.exists():
        label_to_idx = {name: i for i, name in enumerate(CANONICAL_GNAD10_LABELS)}
        train_texts: list[str] = []
        train_labels: list[int] = []
        test_texts: list[str] = []
        test_labels: list[int] = []
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                art = Article.model_validate_json(line)
                idx = label_to_idx[art.true_label]
                if art.split == "train":
                    train_texts.append(art.text)
                    train_labels.append(idx)
                else:
                    test_texts.append(art.text)
                    test_labels.append(idx)
        return GnadSplits(
            train_texts=train_texts,
            train_labels=train_labels,
            test_texts=test_texts,
            test_labels=test_labels,
            label_names=list(CANONICAL_GNAD10_LABELS),
        )

    ds = load_gnad10_raw()
    label_names = list(ds["train"].features["label"].names)
    return GnadSplits(
        train_texts=list(ds["train"]["text"]),
        train_labels=list(ds["train"]["label"]),
        test_texts=list(ds["test"]["text"]),
        test_labels=list(ds["test"]["label"]),
        label_names=label_names,
    )


def load_gnad10_archive(settings: Settings | None = None) -> list[Article]:
    """Load all ~10k articles (train + test) as a unified archive with stable IDs."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    cache_path = settings.data_cache_dir / "gnad10_archive.jsonl"

    if cache_path.exists():
        articles: list[Article] = []
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                articles.append(Article.model_validate_json(line))
        return articles

    ds = load_gnad10_raw()
    label_names = list(ds["train"].features["label"].names)
    articles = []
    counter = 1
    for split_name in ("train", "test"):
        split = ds[split_name]
        for row in split:
            articles.append(
                Article(
                    article_id=f"gnad-{counter:05d}",
                    split=split_name,
                    text=row["text"],
                    true_label=label_names[int(row["label"])],
                )
            )
            counter += 1

    with cache_path.open("w", encoding="utf-8") as fh:
        for art in articles:
            fh.write(art.model_dump_json() + "\n")

    return articles


def load_aggrefact_cnn_sample(
    n: int = 100,
    seed: int = 42,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Load the exact reproducible AggreFact-CNN evaluation sample specified in the brief.

    Licence note: lytang/LLM-AggreFact is gated and evaluation-only. Never train or
    fine-tune on this dataset.
    """
    settings = settings or get_settings()
    token = settings.hf_token
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Accept terms at "
            "https://huggingface.co/datasets/lytang/LLM-AggreFact and add "
            "HF_TOKEN=hf_... to your .env file."
        )

    ds: Dataset = load_dataset(
        "lytang/LLM-AggreFact",
        split="test",
        token=token,
    )
    cnn = ds.filter(lambda r: r["dataset"] == "AggreFact-CNN")
    sample = cnn.shuffle(seed=seed).select(range(min(n, len(cnn))))
    return [
        {
            "index": idx,
            "doc": str(row["doc"]),
            "claim": str(row["claim"]),
            "label": int(row["label"]),
            "model_name": str(row.get("model_name", "")),
        }
        for idx, row in enumerate(sample)
    ]


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
