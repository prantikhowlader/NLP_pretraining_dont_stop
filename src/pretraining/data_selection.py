"""
k-NN data selection for Augmented TAPT.

Implements the data selection strategy from Section 4.2 of
"Don't Stop Pretraining" (Gururangan et al., 2020).

The idea: select relevant examples from a large domain corpus to augment
the task-specific data for TAPT. Uses sentence embeddings + FAISS
nearest-neighbor search to find domain examples most similar to
the task data.

The paper uses VAMPIRE embeddings, but this implementation supports
any sentence embedding model from HuggingFace (e.g., sentence-transformers),
making it more flexible and easier to use.
"""

import logging
import os
from typing import List, Optional

import numpy as np
import torch
from datasets import Dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


def encode_texts(
    texts: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
    device: str = "cpu",
) -> np.ndarray:
    """
    Encode texts into dense embeddings using a sentence-transformer model.

    Args:
        texts: List of text strings.
        model_name: HuggingFace model for encoding.
        batch_size: Encoding batch size.
        device: Device for encoding.

    Returns:
        Numpy array of shape (num_texts, embedding_dim).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)

    logger.info(f"Encoding {len(texts)} texts with {model_name}...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings


def select_knn_data(
    task_texts: List[str],
    domain_texts: List[str],
    k: int = 50,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
    device: str = "cpu",
    output_path: Optional[str] = None,
) -> Dataset:
    """
    Select k nearest neighbors from domain corpus for each task example.

    This implements the Augmented TAPT strategy from the paper:
    1. Embed all task and domain texts
    2. For each task text, find k nearest domain texts using FAISS
    3. Return the selected domain texts (deduplicated)

    Args:
        task_texts: List of task training texts.
        domain_texts: List of domain corpus texts.
        k: Number of nearest neighbors per task text (paper uses 50, 150, or 500).
        embedding_model: Sentence embedding model name.
        batch_size: Batch size for encoding.
        device: Device for embedding computation.
        output_path: Optional path to save selected texts.

    Returns:
        Dataset containing selected domain texts.
    """
    import faiss

    # Encode texts
    logger.info("Encoding task texts...")
    task_embeddings = encode_texts(task_texts, embedding_model, batch_size, device)

    logger.info("Encoding domain texts...")
    domain_embeddings = encode_texts(domain_texts, embedding_model, batch_size, device)

    # Build FAISS index on domain embeddings
    dim = domain_embeddings.shape[1]
    logger.info(f"Building FAISS index (dim={dim}, n={len(domain_texts)})...")

    # Use inner product (cosine similarity since embeddings are normalized)
    index = faiss.IndexFlatIP(dim)
    index.add(domain_embeddings.astype(np.float32))

    # Query: find k nearest domain texts for each task text
    logger.info(f"Searching for {k} nearest neighbors per task text...")
    _, indices = index.search(task_embeddings.astype(np.float32), k)

    # Collect unique selected indices
    selected_indices = set()
    for row in indices:
        for idx in row:
            if idx >= 0:  # FAISS returns -1 for insufficient results
                selected_indices.add(int(idx))

    selected_indices = sorted(selected_indices)
    logger.info(
        f"Selected {len(selected_indices)} unique domain examples "
        f"from {len(domain_texts)} total"
    )

    # Build selected dataset
    selected_texts = [domain_texts[i] for i in selected_indices]

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for text in selected_texts:
                f.write(text.replace("\n", " ") + "\n")
        logger.info(f"Saved selected texts to {output_path}")

    return Dataset.from_dict({"text": selected_texts})
