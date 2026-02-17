"""
Run the full Don't Stop Pretraining pipeline.

Executes the complete adaptation pipeline from the paper:
  1. (Optional) DAPT: Domain-adaptive pretraining on domain corpus
  2. (Optional) TAPT: Task-adaptive pretraining on task data
  3. Fine-tune: Train classifier on downstream task

Examples:
    # Full pipeline: DAPT → TAPT → Fine-tune
    python scripts/run_pipeline.py \
        --model_name_or_path roberta-base \
        --task_name imdb \
        --domain_file /path/to/reviews_corpus.txt \
        --run_dapt --run_tapt \
        --output_dir ./output/full_pipeline_imdb

    # TAPT → Fine-tune only (no DAPT)
    python scripts/run_pipeline.py \
        --model_name_or_path roberta-base \
        --task_name ag \
        --run_tapt \
        --output_dir ./output/tapt_finetune_ag

    # Fine-tune only (baseline)
    python scripts/run_pipeline.py \
        --model_name_or_path roberta-base \
        --task_name imdb \
        --output_dir ./output/baseline_imdb

    # DAPT → TAPT → Fine-tune with BERT
    python scripts/run_pipeline.py \
        --model_name_or_path bert-base-uncased \
        --task_name chemprot \
        --data_dir /path/to/chemprot/ \
        --domain_file /path/to/biomed_corpus.txt \
        --run_dapt --run_tapt \
        --output_dir ./output/bert_pipeline_chemprot
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset
from src.data.datasets import TASK_CONFIGS, get_task_texts, load_domain_corpus, load_task_dataset
from src.models.finetune import FinetuneConfig, run_finetuning, run_multi_seed_finetuning
from src.pretraining.mlm_pretraining import MLMConfig, run_mlm_pretraining

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Full Don't Stop Pretraining Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    parser.add_argument(
        "--model_name_or_path", type=str, default="roberta-base",
        help="Base HuggingFace model to start from.",
    )

    # Task
    parser.add_argument("--task_name", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=None)

    # Pipeline stages
    parser.add_argument("--run_dapt", action="store_true", help="Run DAPT stage.")
    parser.add_argument("--run_tapt", action="store_true", help="Run TAPT stage.")

    # DAPT parameters
    parser.add_argument("--domain_file", type=str, default=None,
                        help="Domain corpus for DAPT (required if --run_dapt).")
    parser.add_argument("--dapt_lr", type=float, default=5e-4)
    parser.add_argument("--dapt_steps", type=int, default=12500)
    parser.add_argument("--dapt_batch_size", type=int, default=16)
    parser.add_argument("--dapt_grad_accum", type=int, default=128)

    # TAPT parameters
    parser.add_argument("--tapt_lr", type=float, default=1e-4)
    parser.add_argument("--tapt_epochs", type=int, default=100)
    parser.add_argument("--tapt_batch_size", type=int, default=16)
    parser.add_argument("--tapt_grad_accum", type=int, default=16)

    # Fine-tuning parameters
    parser.add_argument("--ft_lr", type=float, default=2e-5)
    parser.add_argument("--ft_epochs", type=int, default=10)
    parser.add_argument("--ft_batch_size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Evaluation
    parser.add_argument("--evaluate_on_test", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)

    # Output
    parser.add_argument("--output_dir", type=str, default="./output/pipeline")

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    task_config = TASK_CONFIGS[args.task_name]
    metric = task_config["metric"]

    logger.info("=" * 60)
    logger.info("DON'T STOP PRETRAINING - FULL PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model_name_or_path}")
    logger.info(f"Task: {args.task_name} ({task_config['description']})")
    logger.info(f"Stages: {'DAPT → ' if args.run_dapt else ''}{'TAPT → ' if args.run_tapt else ''}Fine-tune")

    current_model = args.model_name_or_path

    # ---- Stage 1: DAPT ----
    if args.run_dapt:
        if not args.domain_file:
            raise ValueError("--domain_file required for DAPT")

        logger.info("\n" + "=" * 60)
        logger.info("STAGE 1: DOMAIN-ADAPTIVE PRETRAINING (DAPT)")
        logger.info("=" * 60)

        domain_data = load_domain_corpus(args.domain_file)
        dapt_config = MLMConfig(
            model_name_or_path=current_model,
            learning_rate=args.dapt_lr,
            per_device_train_batch_size=args.dapt_batch_size,
            gradient_accumulation_steps=args.dapt_grad_accum,
            max_steps=args.dapt_steps,
            num_train_epochs=None,
            line_by_line=False,
            output_dir=os.path.join(args.output_dir, "dapt"),
            seed=args.seed,
            fp16=args.fp16,
        )
        current_model = run_mlm_pretraining(domain_data, dapt_config)
        logger.info(f"DAPT model saved to: {current_model}")

    # ---- Stage 2: TAPT ----
    if args.run_tapt:
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 2: TASK-ADAPTIVE PRETRAINING (TAPT)")
        logger.info("=" * 60)

        task_texts = get_task_texts(args.task_name, args.data_dir)
        task_data = Dataset.from_dict({"text": task_texts})

        tapt_config = MLMConfig(
            model_name_or_path=current_model,
            learning_rate=args.tapt_lr,
            per_device_train_batch_size=args.tapt_batch_size,
            gradient_accumulation_steps=args.tapt_grad_accum,
            max_steps=-1,
            num_train_epochs=args.tapt_epochs,
            line_by_line=True,
            output_dir=os.path.join(args.output_dir, "tapt"),
            seed=args.seed,
            fp16=args.fp16,
        )
        current_model = run_mlm_pretraining(task_data, tapt_config)
        logger.info(f"TAPT model saved to: {current_model}")

    # ---- Stage 3: Fine-tuning ----
    logger.info("\n" + "=" * 60)
    logger.info("STAGE 3: DOWNSTREAM TASK FINE-TUNING")
    logger.info("=" * 60)

    dataset = load_task_dataset(args.task_name, args.data_dir)

    ft_config = FinetuneConfig(
        model_name_or_path=current_model,
        num_labels=task_config["num_labels"],
        metric=metric,
        learning_rate=args.ft_lr,
        per_device_train_batch_size=args.ft_batch_size,
        num_train_epochs=args.ft_epochs,
        dropout=args.dropout,
        patience=args.patience,
        output_dir=os.path.join(args.output_dir, "finetune"),
        seed=args.seed,
        fp16=args.fp16,
    )

    if args.seeds and len(args.seeds) > 1:
        results = run_multi_seed_finetuning(
            dataset, ft_config, seeds=args.seeds,
            evaluate_on_test=args.evaluate_on_test,
        )
    else:
        if args.seeds:
            ft_config.seed = args.seeds[0]
        results = run_finetuning(
            dataset, ft_config,
            evaluate_on_test=args.evaluate_on_test,
        )

    # Save results
    results_path = os.path.join(args.output_dir, "pipeline_results.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"Results: {results_path}")
    logger.info(f"Model: {os.path.join(args.output_dir, 'finetune', 'final')}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
