"""
Run Task-Adaptive Pretraining (TAPT).

Continues masked language model pretraining on task-specific data.
From Section 3.2 of "Don't Stop Pretraining" (Gururangan et al., 2020).

TAPT is ~60x faster than DAPT and often provides complementary gains.

Examples:
    # TAPT on IMDB task data
    python scripts/run_tapt.py \
        --model_name_or_path roberta-base \
        --task_name imdb \
        --output_dir ./output/tapt_imdb

    # TAPT on local JSONL data
    python scripts/run_tapt.py \
        --model_name_or_path roberta-base \
        --train_file /path/to/task_texts.txt \
        --output_dir ./output/tapt_custom

    # TAPT after DAPT (combined adaptation)
    python scripts/run_tapt.py \
        --model_name_or_path ./output/dapt_biomed/final \
        --task_name chemprot \
        --data_dir /path/to/chemprot/ \
        --output_dir ./output/dapt_tapt_chemprot

    # Augmented TAPT with k-NN data selection
    python scripts/run_tapt.py \
        --model_name_or_path roberta-base \
        --task_name imdb \
        --augment_with_knn \
        --domain_file /path/to/reviews_corpus.txt \
        --knn_k 50 \
        --output_dir ./output/knn_tapt_imdb
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import concatenate_datasets, Dataset
from src.data.datasets import get_task_texts, load_domain_corpus, load_task_dataset
from src.pretraining.data_selection import select_knn_data
from src.pretraining.mlm_pretraining import MLMConfig, run_mlm_pretraining

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Task-Adaptive Pretraining (TAPT)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    parser.add_argument(
        "--model_name_or_path", type=str, default="roberta-base",
        help="HuggingFace model name or path (can be DAPT model output).",
    )
    parser.add_argument("--tokenizer_name", type=str, default=None)

    # Data source (one of these is required)
    parser.add_argument(
        "--task_name", type=str, default=None,
        help="Task name from TASK_CONFIGS (e.g., 'imdb', 'chemprot').",
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Directory with train.jsonl/dev.jsonl/test.jsonl for task.",
    )
    parser.add_argument(
        "--train_file", type=str, default=None,
        help="Direct path to training text file (one doc per line or JSONL).",
    )

    # Data parameters
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--mlm_probability", type=float, default=0.15)

    # Augmented TAPT (k-NN data selection)
    parser.add_argument(
        "--augment_with_knn", action="store_true",
        help="Use k-NN selection to augment task data with domain data.",
    )
    parser.add_argument(
        "--domain_file", type=str, default=None,
        help="Domain corpus for k-NN selection (required if --augment_with_knn).",
    )
    parser.add_argument(
        "--knn_k", type=int, default=50,
        help="Number of nearest neighbors per task example (paper: 50, 150, or 500).",
    )
    parser.add_argument(
        "--embedding_model", type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence embedding model for k-NN selection.",
    )

    # Training
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--weight_decay", type=float, default=0.01)

    # Output
    parser.add_argument("--output_dir", type=str, default="./output/tapt")
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=None)

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")

    return parser.parse_args()


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("TASK-ADAPTIVE PRETRAINING (TAPT)")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model_name_or_path}")

    # Collect task texts
    if args.train_file:
        logger.info(f"Loading texts from file: {args.train_file}")
        train_dataset = load_domain_corpus(args.train_file)
        task_texts = train_dataset["text"]
    elif args.task_name:
        logger.info(f"Loading task texts for: {args.task_name}")
        task_texts = get_task_texts(args.task_name, args.data_dir)
        train_dataset = Dataset.from_dict({"text": task_texts})
    else:
        raise ValueError("Provide either --task_name or --train_file")

    logger.info(f"Task texts: {len(task_texts)}")

    # Augmented TAPT: select additional data from domain corpus
    if args.augment_with_knn:
        if not args.domain_file:
            raise ValueError("--domain_file required for k-NN augmented TAPT")

        logger.info(f"Augmenting with k-NN selection (k={args.knn_k})")
        domain_dataset = load_domain_corpus(args.domain_file)
        domain_texts = domain_dataset["text"]

        selected = select_knn_data(
            task_texts=task_texts,
            domain_texts=domain_texts,
            k=args.knn_k,
            embedding_model=args.embedding_model,
            device=args.device,
            output_path=os.path.join(args.output_dir, "selected_domain_texts.txt"),
        )

        # Combine task + selected domain texts
        train_dataset = concatenate_datasets([train_dataset, selected])
        logger.info(f"Augmented dataset size: {len(train_dataset)}")

    # Configure TAPT
    config = MLMConfig(
        model_name_or_path=args.model_name_or_path,
        tokenizer_name=args.tokenizer_name,
        max_length=args.max_length,
        mlm_probability=args.mlm_probability,
        line_by_line=True,  # Per-document for task data
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=-1,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        output_dir=args.output_dir,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        seed=args.seed,
        fp16=args.fp16,
    )

    # Run TAPT
    model_path = run_mlm_pretraining(train_dataset, config)

    logger.info("=" * 60)
    logger.info(f"TAPT complete! Model saved to: {model_path}")
    logger.info("You can now fine-tune on downstream tasks:")
    logger.info(f"  python scripts/run_finetune.py --model_name_or_path {model_path} ...")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
