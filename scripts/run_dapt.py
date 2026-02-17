"""
Run Domain-Adaptive Pretraining (DAPT).

Continues masked language model pretraining on a domain-specific corpus.
From Section 3.1 of "Don't Stop Pretraining" (Gururangan et al., 2020).

Examples:
    # DAPT with RoBERTa on biomedical text
    python scripts/run_dapt.py \
        --model_name_or_path roberta-base \
        --train_file /path/to/biomed_corpus.txt \
        --output_dir ./output/dapt_biomed

    # DAPT with a different model (e.g., BERT, DeBERTa)
    python scripts/run_dapt.py \
        --model_name_or_path bert-base-uncased \
        --train_file /path/to/domain_corpus.txt \
        --output_dir ./output/dapt_bert

    # DAPT with custom hyperparameters
    python scripts/run_dapt.py \
        --model_name_or_path roberta-base \
        --train_file /path/to/corpus.txt \
        --output_dir ./output/dapt_custom \
        --learning_rate 0.0003 \
        --max_steps 25000 \
        --fp16
"""

import argparse
import logging
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.datasets import load_domain_corpus
from src.pretraining.mlm_pretraining import MLMConfig, run_mlm_pretraining

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Domain-Adaptive Pretraining (DAPT)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    parser.add_argument(
        "--model_name_or_path", type=str, default="roberta-base",
        help="HuggingFace model name or path to continue pretraining from.",
    )
    parser.add_argument(
        "--tokenizer_name", type=str, default=None,
        help="Tokenizer name (defaults to model_name_or_path).",
    )

    # Data
    parser.add_argument(
        "--train_file", type=str, required=True,
        help="Path to domain corpus. Plain text (one doc per line) or JSONL with 'text' field.",
    )
    parser.add_argument(
        "--eval_file", type=str, default=None,
        help="Optional evaluation file (same format as train_file).",
    )
    parser.add_argument(
        "--max_lines", type=int, default=None,
        help="Max lines to load from corpus (for debugging).",
    )
    parser.add_argument(
        "--max_length", type=int, default=512,
        help="Maximum sequence length.",
    )
    parser.add_argument(
        "--mlm_probability", type=float, default=0.15,
        help="Masking probability (paper: 0.15).",
    )
    parser.add_argument(
        "--line_by_line", action="store_true",
        help="Tokenize each line separately (default: group into blocks).",
    )

    # Training
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=128)
    parser.add_argument("--max_steps", type=int, default=12500)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--weight_decay", type=float, default=0.01)

    # Output
    parser.add_argument(
        "--output_dir", type=str, default="./output/dapt",
        help="Output directory for pretrained model.",
    )
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--logging_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=None)

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("DOMAIN-ADAPTIVE PRETRAINING (DAPT)")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model_name_or_path}")
    logger.info(f"Corpus: {args.train_file}")
    logger.info(f"Output: {args.output_dir}")

    # Load domain corpus
    train_dataset = load_domain_corpus(args.train_file, max_lines=args.max_lines)
    logger.info(f"Loaded {len(train_dataset)} documents")

    eval_dataset = None
    if args.eval_file:
        eval_dataset = load_domain_corpus(args.eval_file)
        logger.info(f"Loaded {len(eval_dataset)} eval documents")

    # Configure DAPT
    config = MLMConfig(
        model_name_or_path=args.model_name_or_path,
        tokenizer_name=args.tokenizer_name,
        max_length=args.max_length,
        mlm_probability=args.mlm_probability,
        line_by_line=args.line_by_line,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        num_train_epochs=None,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        output_dir=args.output_dir,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        seed=args.seed,
        fp16=args.fp16,
    )

    # Run DAPT
    model_path = run_mlm_pretraining(train_dataset, config, eval_dataset)

    logger.info("=" * 60)
    logger.info(f"DAPT complete! Model saved to: {model_path}")
    logger.info("You can now use this model for TAPT or fine-tuning:")
    logger.info(f"  python scripts/run_tapt.py --model_name_or_path {model_path} ...")
    logger.info(f"  python scripts/run_finetune.py --model_name_or_path {model_path} ...")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
