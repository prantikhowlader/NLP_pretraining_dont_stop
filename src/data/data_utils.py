"""
Data processing utilities for MLM pretraining and classification fine-tuning.
"""

from typing import Dict, List, Optional

from datasets import Dataset
from transformers import PreTrainedTokenizerBase


def prepare_mlm_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
    text_column: str = "text",
) -> Dataset:
    """
    Tokenize a text dataset for masked language modeling.

    Follows the paper's approach: tokenize with max_length=512,
    with truncation and padding handled by the data collator.

    Args:
        dataset: Dataset with a text column.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length (512 in the paper).
        text_column: Name of the text column.

    Returns:
        Tokenized dataset ready for MLM training.
    """
    def tokenize_function(examples):
        return tokenizer(
            examples[text_column],
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
        )

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing for MLM",
    )

    return tokenized


def prepare_mlm_dataset_grouped(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
    text_column: str = "text",
) -> Dataset:
    """
    Tokenize and group texts into fixed-length blocks for MLM.

    This is more efficient for DAPT where we have large corpora.
    Concatenates all texts, then splits into blocks of max_length.

    Args:
        dataset: Dataset with a text column.
        tokenizer: HuggingFace tokenizer.
        max_length: Block size (512 in the paper).
        text_column: Name of the text column.

    Returns:
        Tokenized dataset with fixed-length blocks.
    """
    def tokenize_function(examples):
        return tokenizer(
            examples[text_column],
            return_special_tokens_mask=True,
        )

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    def group_texts(examples):
        # Concatenate all texts
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated["input_ids"])
        # Drop the last incomplete block
        total_length = (total_length // max_length) * max_length
        # Split into chunks of max_length
        result = {
            k: [t[i : i + max_length] for i in range(0, total_length, max_length)]
            for k, t in concatenated.items()
        }
        return result

    grouped = tokenized.map(
        group_texts,
        batched=True,
        desc="Grouping texts into blocks",
    )

    return grouped


def prepare_classification_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
    text_column: str = "text",
    label_column: str = "label",
    label_map: Optional[Dict[str, int]] = None,
) -> Dataset:
    """
    Tokenize a dataset for text classification.

    Args:
        dataset: Dataset with text and label columns.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length (512 in the paper).
        text_column: Name of the text column.
        label_column: Name of the label column.
        label_map: Optional mapping from string labels to integers.

    Returns:
        Tokenized dataset ready for classification.
    """
    # Build label map if labels are strings
    if label_map is None:
        labels = dataset.unique(label_column)
        if isinstance(labels[0], str):
            label_map = {label: i for i, label in enumerate(sorted(labels))}

    def process_function(examples):
        tokenized = tokenizer(
            examples[text_column],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

        if label_map is not None:
            tokenized["labels"] = [
                label_map[l] if isinstance(l, str) else l
                for l in examples[label_column]
            ]
        else:
            tokenized["labels"] = examples[label_column]

        return tokenized

    columns_to_remove = [c for c in dataset.column_names if c != "labels"]
    processed = dataset.map(
        process_function,
        batched=True,
        remove_columns=columns_to_remove,
        desc="Tokenizing for classification",
    )

    return processed, label_map


def build_label_map(dataset: Dataset, label_column: str = "label") -> Dict[str, int]:
    """Build a label-to-integer mapping from the training data."""
    labels = dataset.unique(label_column)
    if isinstance(labels[0], str):
        return {label: i for i, label in enumerate(sorted(labels))}
    return None
