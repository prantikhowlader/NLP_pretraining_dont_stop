"""
Run k-NN data selection for Augmented TAPT.

Selects relevant examples from a domain corpus using nearest-neighbor
search, to augment task data for TAPT.
From Section 4.2 of "Don't Stop Pretraining" (Gururangan et al., 2020).

Examples:
    # Select 50 nearest neighbors per task example
    python scripts/run_data_selection.py \
        --task_name imdb \
        --domain_file /path/to/reviews_corpus.txt \
        --k 50 \
        --output_file ./output/selected_domain_texts.txt

    # Use custom data and embedding model
    python scripts/run_data_selection.py \
        --task_file /path/to/task_train.jsonl \
        --domain_file /path/to/domain_corpus.txt \
        --k 150 \
        --embedding_model sentence-transformers/all-mpnet-base-v2 \
        --output_file ./output/selected.txt
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.datasets import get_task_texts, load_domain_corpus
from src.pretraining.data_selection import select_knn_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="k-NN data selection for Augmented TAPT",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Task data (one of these required)
    parser.add_argument(
        "--task_name", type=str, default=None,
        help="Task name from TASK_CONFIGS.",
    )
    parser.add_argument(
        "--task_file", type=str, default=None,
        help="Path to task text file (JSONL with 'text' field or plain text).",
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Data directory for the task (if using --task_name with local data).",
    )

    # Domain data
    parser.add_argument(
        "--domain_file", type=str, required=True,
        help="Path to domain corpus file.",
    )
    parser.add_argument(
        "--max_domain_lines", type=int, default=None,
        help="Maximum number of domain lines to load.",
    )

    # Selection parameters
    parser.add_argument(
        "--k", type=int, default=50,
        help="Number of nearest neighbors per task example (paper: 50, 150, 500).",
    )
    parser.add_argument(
        "--embedding_model", type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence embedding model for similarity computation.",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")

    # Output
    parser.add_argument(
        "--output_file", type=str, required=True,
        help="Path to save selected domain texts (one per line).",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("k-NN DATA SELECTION FOR AUGMENTED TAPT")
    logger.info("=" * 60)

    # Load task texts
    if args.task_name:
        task_texts = get_task_texts(args.task_name, args.data_dir)
    elif args.task_file:
        ds = load_domain_corpus(args.task_file)
        task_texts = ds["text"]
    else:
        raise ValueError("Provide either --task_name or --task_file")

    logger.info(f"Task texts: {len(task_texts)}")

    # Load domain corpus
    domain_ds = load_domain_corpus(args.domain_file, max_lines=args.max_domain_lines)
    domain_texts = domain_ds["text"]
    logger.info(f"Domain texts: {len(domain_texts)}")

    # Run selection
    selected = select_knn_data(
        task_texts=task_texts,
        domain_texts=domain_texts,
        k=args.k,
        embedding_model=args.embedding_model,
        batch_size=args.batch_size,
        device=args.device,
        output_path=args.output_file,
    )

    logger.info("=" * 60)
    logger.info(f"Selected {len(selected)} domain examples → {args.output_file}")
    logger.info("Use this file for Augmented TAPT:")
    logger.info(f"  python scripts/run_tapt.py --train_file {args.output_file} ...")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
