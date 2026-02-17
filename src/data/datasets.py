"""
Dataset definitions for "Don't Stop Pretraining" (Gururangan et al., 2020).

Defines the 4 domains and 8 downstream tasks from the paper.
Supports loading from HuggingFace datasets or local JSONL files.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from datasets import Dataset, DatasetDict, load_dataset

# ============================================================================
# Task configurations matching Table 1 of the paper
# ============================================================================

TASK_CONFIGS = {
    # ---------- Biomedical domain ----------
    "chemprot": {
        "domain": "biomed",
        "num_labels": 13,
        "metric": "micro-f1",
        "hf_dataset": None,  # No direct HF dataset; use local JSONL
        "description": "Chemical-protein interaction classification",
    },
    "rct-20k": {
        "domain": "biomed",
        "num_labels": 5,
        "metric": "micro-f1",
        "hf_dataset": None,
        "description": "PubMed RCT sentence role classification (20k)",
    },
    "rct-sample": {
        "domain": "biomed",
        "num_labels": 5,
        "metric": "micro-f1",
        "hf_dataset": None,
        "description": "PubMed RCT sentence role classification (500 sample)",
    },
    # ---------- Computer Science domain ----------
    "citation_intent": {
        "domain": "cs",
        "num_labels": 6,
        "metric": "macro-f1",
        "hf_dataset": ("allenai/scirepeval", "cite_prediction_new"),
        "description": "ACL-ARC citation intent classification",
    },
    "sciie": {
        "domain": "cs",
        "num_labels": 7,
        "metric": "macro-f1",
        "hf_dataset": None,
        "description": "SciERC relation classification",
    },
    # ---------- News domain ----------
    "hyperpartisan_news": {
        "domain": "news",
        "num_labels": 2,
        "metric": "macro-f1",
        "hf_dataset": ("hyperpartisan_news_detection", "byarticle"),
        "description": "Hyperpartisan news detection",
    },
    "ag": {
        "domain": "news",
        "num_labels": 4,
        "metric": "macro-f1",
        "hf_dataset": "ag_news",
        "description": "AG News topic classification",
    },
    # ---------- Reviews domain ----------
    "imdb": {
        "domain": "reviews",
        "num_labels": 2,
        "metric": "macro-f1",
        "hf_dataset": "imdb",
        "description": "IMDB sentiment classification",
    },
    "amazon": {
        "domain": "reviews",
        "num_labels": 2,
        "metric": "macro-f1",
        "hf_dataset": ("amazon_polarity",),
        "description": "Amazon review helpfulness prediction",
    },
}

# Domain corpus info (Table 2 of the paper)
DOMAIN_CONFIGS = {
    "biomed": {
        "description": "Biomedical papers from S2ORC",
        "approx_tokens": "7.55B",
        "approx_size_gb": 47,
    },
    "cs": {
        "description": "CS papers from S2ORC",
        "approx_tokens": "8.10B",
        "approx_size_gb": 48,
    },
    "news": {
        "description": "News articles from RealNews",
        "approx_tokens": "6.66B",
        "approx_size_gb": 39,
    },
    "reviews": {
        "description": "Amazon reviews",
        "approx_tokens": "2.11B",
        "approx_size_gb": 11,
    },
}


def _load_jsonl(file_path: str) -> List[Dict]:
    """Load a JSONL file into a list of dicts."""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_task_dataset(
    task_name: str,
    data_dir: Optional[str] = None,
) -> DatasetDict:
    """
    Load a downstream task dataset.

    Supports two modes:
    1. Local JSONL files: Provide data_dir containing train.jsonl, dev.jsonl, test.jsonl
       Each line: {"text": "...", "label": "..."}
    2. HuggingFace datasets: Automatically downloaded if no data_dir is provided
       and the task has an hf_dataset configured.

    Args:
        task_name: One of the keys in TASK_CONFIGS.
        data_dir: Path to directory containing train.jsonl, dev.jsonl, test.jsonl.

    Returns:
        DatasetDict with 'train', 'validation', and 'test' splits.
    """
    if task_name not in TASK_CONFIGS:
        raise ValueError(
            f"Unknown task '{task_name}'. Available: {list(TASK_CONFIGS.keys())}"
        )

    config = TASK_CONFIGS[task_name]

    # Try local JSONL files first
    if data_dir is not None:
        return _load_from_jsonl(data_dir)

    # Try HuggingFace datasets
    if config["hf_dataset"] is not None:
        return _load_from_hf(task_name, config)

    raise ValueError(
        f"No data_dir provided and no HuggingFace dataset configured for '{task_name}'. "
        f"Please provide a data_dir with train.jsonl, dev.jsonl, test.jsonl files. "
        f"Each line should be: {{\"text\": \"...\", \"label\": \"...\"}}"
    )


def _load_from_jsonl(data_dir: str) -> DatasetDict:
    """Load train/dev/test splits from JSONL files."""
    data_dir = Path(data_dir)
    splits = {}

    for split_name, file_names in [
        ("train", ["train.jsonl", "train.json"]),
        ("validation", ["dev.jsonl", "dev.json", "validation.jsonl"]),
        ("test", ["test.jsonl", "test.json"]),
    ]:
        for fname in file_names:
            fpath = data_dir / fname
            if fpath.exists():
                records = _load_jsonl(str(fpath))
                splits[split_name] = Dataset.from_list(records)
                break

    if "train" not in splits:
        raise FileNotFoundError(f"No training file found in {data_dir}")

    return DatasetDict(splits)


def _load_from_hf(task_name: str, config: dict) -> DatasetDict:
    """Load dataset from HuggingFace Hub and normalize columns."""
    hf_config = config["hf_dataset"]

    if task_name == "ag":
        ds = load_dataset("ag_news")
        # ag_news has train/test; split train for validation
        train_val = ds["train"].train_test_split(test_size=5000, seed=42)
        return DatasetDict({
            "train": train_val["train"],
            "validation": train_val["test"],
            "test": ds["test"],
        })

    elif task_name == "imdb":
        ds = load_dataset("imdb")
        # IMDB has train/test + unsupervised; split train for validation
        train_val = ds["train"].train_test_split(test_size=5000, seed=42)
        return DatasetDict({
            "train": train_val["train"],
            "validation": train_val["test"],
            "test": ds["test"],
        })

    elif task_name == "hyperpartisan_news":
        ds = load_dataset("hyperpartisan_news_detection", "byarticle",
                          trust_remote_code=True)
        # This dataset is small; do train/val/test split
        full = ds["train"]
        train_test = full.train_test_split(test_size=0.2, seed=42)
        train_val = train_test["train"].train_test_split(test_size=0.15, seed=42)
        return DatasetDict({
            "train": train_val["train"],
            "validation": train_val["test"],
            "test": train_test["test"],
        })

    elif task_name == "amazon":
        ds = load_dataset("amazon_polarity")
        # Subsample for tractability (paper uses 115K train)
        train_sub = ds["train"].shuffle(seed=42).select(range(min(115251, len(ds["train"]))))
        test_sub = ds["test"].shuffle(seed=42).select(range(min(25000, len(ds["test"]))))
        train_val = train_sub.train_test_split(test_size=5000, seed=42)
        # Rename 'content' to 'text'
        def rename_cols(example):
            return {"text": example["content"], "label": example["label"]}
        return DatasetDict({
            "train": train_val["train"].map(rename_cols),
            "validation": train_val["test"].map(rename_cols),
            "test": test_sub.map(rename_cols),
        })

    else:
        # Generic loading
        if isinstance(hf_config, tuple):
            ds = load_dataset(*hf_config, trust_remote_code=True)
        else:
            ds = load_dataset(hf_config, trust_remote_code=True)
        return ds


def load_domain_corpus(
    corpus_path: str,
    max_lines: Optional[int] = None,
) -> Dataset:
    """
    Load a domain corpus for DAPT.

    The corpus should be a plain text file with one document per line,
    or a JSONL file with a 'text' field.

    Args:
        corpus_path: Path to the corpus file.
        max_lines: Maximum number of lines to load (for debugging).

    Returns:
        Dataset with a 'text' column.
    """
    corpus_path = Path(corpus_path)

    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    texts = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_lines is not None and i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue

            # Try JSONL format first
            if line.startswith("{"):
                try:
                    record = json.loads(line)
                    texts.append(record.get("text", line))
                    continue
                except json.JSONDecodeError:
                    pass
            texts.append(line)

    return Dataset.from_dict({"text": texts})


def get_task_texts(task_name: str, data_dir: Optional[str] = None) -> List[str]:
    """
    Extract all text from a task dataset (for TAPT).

    Returns texts from train (and unlabeled, if available) splits.
    """
    ds = load_task_dataset(task_name, data_dir)
    texts = []
    for split in ["train", "validation", "test"]:
        if split in ds:
            for example in ds[split]:
                texts.append(example["text"])
    return texts
