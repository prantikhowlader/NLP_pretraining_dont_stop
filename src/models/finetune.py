"""
Downstream task fine-tuning module.

Implements the fine-tuning procedure from Section 3 of
"Don't Stop Pretraining" (Gururangan et al., 2020).

Architecture: Pretrained Transformer → [CLS] → Feedforward → Softmax
Hyperparameters: lr=2e-5, batch=16, epochs=10, dropout=0.1, patience=3

This module is model-agnostic and works with any HuggingFace model.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import DatasetDict
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.data.data_utils import build_label_map, prepare_classification_dataset
from src.utils.training_utils import compute_metrics_fn, set_seed

logger = logging.getLogger(__name__)


@dataclass
class FinetuneConfig:
    """Configuration for downstream task fine-tuning."""

    # Model
    model_name_or_path: str = "roberta-base"
    tokenizer_name: Optional[str] = None

    # Task
    num_labels: int = 2
    metric: str = "macro-f1"  # "macro-f1" or "micro-f1"

    # Data
    max_length: int = 512

    # Training — Paper defaults (Table 8)
    learning_rate: float = 2e-5
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 64
    num_train_epochs: int = 10
    weight_decay: float = 0.1
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    dropout: float = 0.1

    # Architecture
    feedforward_width_multiplier: int = 1
    num_feedforward_layers: int = 1

    # Early stopping (paper: patience=3)
    patience: int = 3

    # Output
    output_dir: str = "./finetuned_model"
    logging_steps: int = 50

    # Misc
    seed: int = 42
    fp16: bool = False
    dataloader_num_workers: int = 4


def run_finetuning(
    dataset: DatasetDict,
    config: FinetuneConfig,
    evaluate_on_test: bool = True,
) -> Dict:
    """
    Fine-tune a pretrained model on a downstream classification task.

    Args:
        dataset: DatasetDict with 'train', 'validation', and optionally 'test' splits.
        config: Fine-tuning configuration.
        evaluate_on_test: Whether to evaluate on test set after training.

    Returns:
        Dictionary with training results and test metrics.
    """
    set_seed(config.seed)

    # Load tokenizer
    tokenizer_name = config.tokenizer_name or config.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Build label map from training data
    label_map = build_label_map(dataset["train"])

    # Tokenize all splits
    processed_splits = {}
    for split_name in dataset:
        processed_splits[split_name], label_map = prepare_classification_dataset(
            dataset[split_name],
            tokenizer,
            max_length=config.max_length,
            label_map=label_map,
        )

    num_labels = config.num_labels
    if label_map is not None:
        num_labels = len(label_map)
        logger.info(f"Label map: {label_map}")

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name_or_path,
        num_labels=num_labels,
        classifier_dropout=config.dropout,
    )

    logger.info(f"Model: {config.model_name_or_path}")
    logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Num labels: {num_labels}")

    # Determine best metric for model selection
    metric_for_best = "f1"

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        overwrite_output_dir=True,
        # Training
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        # Optimizer (paper: Adam, lr=2e-5, weight_decay=0.1)
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="linear",
        max_grad_norm=config.max_grad_norm,
        # Evaluation & saving
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best,
        greater_is_better=True,
        # Logging
        logging_steps=config.logging_steps,
        logging_dir=os.path.join(config.output_dir, "logs"),
        # Misc
        seed=config.seed,
        fp16=config.fp16,
        dataloader_num_workers=config.dataloader_num_workers,
        report_to="none",
    )

    compute_metrics = compute_metrics_fn(config.metric)

    callbacks = []
    if config.patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=config.patience))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_splits["train"],
        eval_dataset=processed_splits.get("validation"),
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    # Train
    logger.info("Starting fine-tuning...")
    train_result = trainer.train()

    results = {
        "train": train_result.metrics,
    }

    # Evaluate on validation
    if "validation" in processed_splits:
        val_metrics = trainer.evaluate(processed_splits["validation"])
        results["validation"] = val_metrics
        logger.info(f"Validation metrics: {val_metrics}")

    # Evaluate on test
    if evaluate_on_test and "test" in processed_splits:
        test_metrics = trainer.evaluate(processed_splits["test"])
        results["test"] = test_metrics
        logger.info(f"Test metrics: {test_metrics}")

    # Save final model
    final_dir = os.path.join(config.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    # Save label map
    if label_map is not None:
        import json
        with open(os.path.join(final_dir, "label_map.json"), "w") as f:
            json.dump(label_map, f, indent=2)

    logger.info(f"Model saved to {final_dir}")

    return results


def run_multi_seed_finetuning(
    dataset: DatasetDict,
    config: FinetuneConfig,
    seeds: List[int] = [1, 2, 3, 4, 5],
    evaluate_on_test: bool = True,
) -> Dict:
    """
    Run fine-tuning with multiple seeds and report mean ± std.

    The paper reports results averaged over 5 random seeds.

    Args:
        dataset: DatasetDict with splits.
        config: Fine-tuning configuration.
        seeds: List of random seeds.
        evaluate_on_test: Whether to evaluate on test.

    Returns:
        Dictionary with per-seed results and aggregated statistics.
    """
    all_results = []
    base_output_dir = config.output_dir

    for seed in seeds:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running with seed {seed}")
        logger.info(f"{'='*60}")

        config.seed = seed
        config.output_dir = os.path.join(base_output_dir, f"seed_{seed}")

        result = run_finetuning(dataset, config, evaluate_on_test)
        all_results.append(result)

    # Aggregate results
    aggregated = {}
    for split in ["validation", "test"]:
        split_metrics = [r[split] for r in all_results if split in r]
        if split_metrics:
            metric_keys = split_metrics[0].keys()
            aggregated[split] = {}
            for key in metric_keys:
                values = [m[key] for m in split_metrics]
                aggregated[split][key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "values": values,
                }

    logger.info("\n" + "=" * 60)
    logger.info("AGGREGATED RESULTS (mean ± std)")
    logger.info("=" * 60)
    for split, metrics in aggregated.items():
        logger.info(f"\n{split.upper()}:")
        for key, stats in metrics.items():
            logger.info(f"  {key}: {stats['mean']:.4f} ± {stats['std']:.4f}")

    return {
        "per_seed": all_results,
        "aggregated": aggregated,
    }
