"""
Training utilities for the Don't Stop Pretraining pipeline.
"""

import os
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def set_seed(seed: int):
    """Set random seed for reproducibility (paper uses 5 seeds)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_id: int = -1) -> torch.device:
    """Get torch device."""
    if device_id >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{device_id}")
    return torch.device("cpu")


def compute_metrics_fn(metric_name: str):
    """
    Return a compute_metrics function for the HuggingFace Trainer.

    Matches the paper's evaluation:
    - micro-f1: used for ChemProt, RCT
    - macro-f1: used for ACL-ARC, SciERC, HyperPartisan, AGNews, IMDB, Amazon

    Args:
        metric_name: One of 'micro-f1', 'macro-f1'.

    Returns:
        A function compatible with HuggingFace Trainer's compute_metrics.
    """
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)

        acc = accuracy_score(labels, predictions)

        if metric_name == "micro-f1":
            f1 = f1_score(labels, predictions, average="micro")
        else:
            f1 = f1_score(labels, predictions, average="macro")

        return {
            "accuracy": acc,
            "f1": f1,
        }

    return compute_metrics


def get_optimizer_grouped_params(model, learning_rate: float, weight_decay: float = 0.01):
    """
    Get optimizer parameter groups with weight decay.

    Following the paper: no weight decay for bias and LayerNorm parameters.
    """
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    return optimizer_grouped_parameters
