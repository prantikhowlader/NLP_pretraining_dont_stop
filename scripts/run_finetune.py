"""
Run downstream task fine-tuning.

Fine-tunes a pretrained (or adapted) model on a classification task.
From Section 3 of "Don't Stop Pretraining" (Gururangan et al., 2020).

Examples:
    # Fine-tune base RoBERTa on IMDB
    python scripts/run_finetune.py \
        --model_name_or_path roberta-base \
        --task_name imdb \
        --output_dir ./output/finetune_imdb

    # Fine-tune DAPT model on ChemProt
    python scripts/run_finetune.py \
        --model_name_or_path ./output/dapt_biomed/final \
        --task_name chemprot \
        --data_dir /path/to/chemprot/ \
        --metric micro-f1 \
        --output_dir ./output/finetune_dapt_chemprot

    # Fine-tune DAPT+TAPT model
    python scripts/run_finetune.py \
        --model_name_or_path ./output/dapt_tapt_chemprot/final \
        --task_name chemprot \
        --data_dir /path/to/chemprot/ \
        --output_dir ./output/finetune_dapt_tapt_chemprot

    # Multi-seed evaluation (paper reports mean ± std over 5 seeds)
    python scripts/run_finetune.py \
        --model_name_or_path roberta-base \
        --task_name imdb \
        --seeds 1 2 3 4 5 \
        --output_dir ./output/finetune_imdb_multi

    # Use any HuggingFace model (BERT, DeBERTa, etc.)
    python scripts/run_finetune.py \
        --model_name_or_path microsoft/deberta-v3-base \
        --task_name ag \
        --output_dir ./output/finetune_deberta_ag
"""

import argparse
import json
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.datasets import TASK_CONFIGS, load_task_dataset
from src.models.finetune import FinetuneConfig, run_finetuning, run_multi_seed_finetuning

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Downstream task fine-tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    parser.add_argument(
        "--model_name_or_path", type=str, default="roberta-base",
        help="HuggingFace model name or path to adapted model.",
    )
    parser.add_argument("--tokenizer_name", type=str, default=None)

    # Task
    parser.add_argument(
        "--task_name", type=str, required=True,
        help=f"Task name. Options: {list(TASK_CONFIGS.keys())}",
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Directory with train.jsonl/dev.jsonl/test.jsonl.",
    )
    parser.add_argument(
        "--metric", type=str, default=None,
        help="Evaluation metric. Default: from task config. Options: macro-f1, micro-f1.",
    )

    # Training hyperparameters (paper defaults)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=64)
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)

    # Architecture
    parser.add_argument("--feedforward_width_multiplier", type=int, default=1)
    parser.add_argument("--num_feedforward_layers", type=int, default=1)

    # Evaluation
    parser.add_argument(
        "--evaluate_on_test", action="store_true",
        help="Evaluate on test set after training.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Run with multiple seeds and report mean ± std (paper uses 5 seeds).",
    )

    # Output
    parser.add_argument("--output_dir", type=str, default="./output/finetune")
    parser.add_argument("--logging_steps", type=int, default=50)

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    # Get task config
    if args.task_name not in TASK_CONFIGS:
        raise ValueError(
            f"Unknown task '{args.task_name}'. Available: {list(TASK_CONFIGS.keys())}"
        )
    task_config = TASK_CONFIGS[args.task_name]
    metric = args.metric or task_config["metric"]

    logger.info("=" * 60)
    logger.info("DOWNSTREAM TASK FINE-TUNING")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model_name_or_path}")
    logger.info(f"Task: {args.task_name} ({task_config['description']})")
    logger.info(f"Domain: {task_config['domain']}")
    logger.info(f"Metric: {metric}")

    # Load dataset
    dataset = load_task_dataset(args.task_name, args.data_dir)
    for split_name in dataset:
        logger.info(f"  {split_name}: {len(dataset[split_name])} examples")

    # Configure fine-tuning
    config = FinetuneConfig(
        model_name_or_path=args.model_name_or_path,
        tokenizer_name=args.tokenizer_name,
        num_labels=task_config["num_labels"],
        metric=metric,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        dropout=args.dropout,
        patience=args.patience,
        feedforward_width_multiplier=args.feedforward_width_multiplier,
        num_feedforward_layers=args.num_feedforward_layers,
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        seed=args.seed,
        fp16=args.fp16,
    )

    # Run fine-tuning
    if args.seeds and len(args.seeds) > 1:
        results = run_multi_seed_finetuning(
            dataset, config, seeds=args.seeds,
            evaluate_on_test=args.evaluate_on_test,
        )
    else:
        if args.seeds:
            config.seed = args.seeds[0]
        results = run_finetuning(
            dataset, config,
            evaluate_on_test=args.evaluate_on_test,
        )

    # Save results
    results_path = os.path.join(args.output_dir, "results.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {results_path}")

    logger.info("=" * 60)
    logger.info("FINE-TUNING COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
