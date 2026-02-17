"""
Masked Language Model pretraining for DAPT and TAPT.

Implements Domain-Adaptive Pretraining (DAPT) and Task-Adaptive Pretraining (TAPT)
from "Don't Stop Pretraining" (Gururangan et al., 2020).

Both DAPT and TAPT use the same MLM objective -- the difference is the data:
  - DAPT: Large domain-specific corpus (e.g., biomedical papers)
  - TAPT: Task-specific data (e.g., the training set of a downstream task)

This module is model-agnostic: any HuggingFace causal/masked LM can be used.

Paper hyperparameters:
  DAPT: lr=5e-4, batch_size=2048 (via accumulation), 12.5K steps, warmup=6%
  TAPT: lr=1e-4, batch_size=256, 100 epochs, warmup=6%
"""

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Optional

from datasets import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.data.data_utils import prepare_mlm_dataset, prepare_mlm_dataset_grouped
from src.utils.training_utils import set_seed

logger = logging.getLogger(__name__)


@dataclass
class MLMConfig:
    """Configuration for MLM pretraining (DAPT or TAPT)."""

    # Model
    model_name_or_path: str = "roberta-base"
    tokenizer_name: Optional[str] = None  # defaults to model_name_or_path

    # Data
    max_length: int = 512
    mlm_probability: float = 0.15  # Paper: 15% masking
    line_by_line: bool = False  # True: per-doc tokenization; False: grouped blocks

    # Training — DAPT defaults (override for TAPT)
    learning_rate: float = 5e-4
    per_device_train_batch_size: int = 16
    gradient_accumulation_steps: int = 128  # effective batch = 16 * 128 = 2048
    max_steps: int = 12500  # Paper: 12.5K steps for DAPT
    num_train_epochs: Optional[float] = None  # Set for TAPT (100 epochs)
    warmup_ratio: float = 0.06  # Paper: 6% warmup
    weight_decay: float = 0.01

    # Adam optimizer (paper: beta1=0.9, beta2=0.98, eps=1e-6)
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_epsilon: float = 1e-6

    # Output
    output_dir: str = "./pretrained_model"
    save_steps: int = 500
    logging_steps: int = 100
    eval_steps: Optional[int] = None

    # Misc
    seed: int = 42
    fp16: bool = False
    dataloader_num_workers: int = 4


# Preset configs matching the paper
DAPT_DEFAULTS = MLMConfig(
    learning_rate=5e-4,
    per_device_train_batch_size=16,
    gradient_accumulation_steps=128,
    max_steps=12500,
    num_train_epochs=None,
    line_by_line=False,  # Grouped blocks for large corpora
)

TAPT_DEFAULTS = MLMConfig(
    learning_rate=1e-4,
    per_device_train_batch_size=16,
    gradient_accumulation_steps=16,  # effective batch = 256
    max_steps=-1,
    num_train_epochs=100,
    line_by_line=True,  # Per-document for task data
)


def run_mlm_pretraining(
    train_dataset: Dataset,
    config: MLMConfig,
    eval_dataset: Optional[Dataset] = None,
) -> str:
    """
    Run masked language model pretraining (DAPT or TAPT).

    Args:
        train_dataset: Dataset with a 'text' column.
        config: MLM training configuration.
        eval_dataset: Optional validation dataset with a 'text' column.

    Returns:
        Path to the saved pretrained model.
    """
    set_seed(config.seed)

    # Load tokenizer and model
    tokenizer_name = config.tokenizer_name or config.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForMaskedLM.from_pretrained(config.model_name_or_path)

    logger.info(f"Loaded model: {config.model_name_or_path}")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Tokenize data
    if config.line_by_line:
        tokenized_train = prepare_mlm_dataset(
            train_dataset, tokenizer, config.max_length
        )
        tokenized_eval = (
            prepare_mlm_dataset(eval_dataset, tokenizer, config.max_length)
            if eval_dataset is not None
            else None
        )
    else:
        tokenized_train = prepare_mlm_dataset_grouped(
            train_dataset, tokenizer, config.max_length
        )
        tokenized_eval = (
            prepare_mlm_dataset_grouped(eval_dataset, tokenizer, config.max_length)
            if eval_dataset is not None
            else None
        )

    logger.info(f"Training examples: {len(tokenized_train)}")

    # Data collator for MLM (handles random masking each epoch)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=config.mlm_probability,
    )

    # Determine training strategy
    use_steps = config.max_steps > 0 and config.num_train_epochs is None

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        overwrite_output_dir=True,
        # Training schedule
        num_train_epochs=config.num_train_epochs if not use_steps else 1,
        max_steps=config.max_steps if use_steps else -1,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        # Optimizer (matches paper: Adam with beta1=0.9, beta2=0.98)
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        adam_beta1=config.adam_beta1,
        adam_beta2=config.adam_beta2,
        adam_epsilon=config.adam_epsilon,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        # Saving & logging
        save_steps=config.save_steps,
        save_total_limit=3,
        logging_steps=config.logging_steps,
        logging_dir=os.path.join(config.output_dir, "logs"),
        # Evaluation
        eval_strategy="steps" if (tokenized_eval and config.eval_steps) else "no",
        eval_steps=config.eval_steps,
        # Misc
        seed=config.seed,
        fp16=config.fp16,
        dataloader_num_workers=config.dataloader_num_workers,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
    )

    logger.info("Starting MLM pretraining...")
    trainer.train()

    # Save final model and tokenizer
    final_dir = os.path.join(config.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    logger.info(f"Model saved to {final_dir}")
    return final_dir
