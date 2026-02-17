"""
Transformer-based text classifier for downstream task fine-tuning.

Implements the classification architecture from the paper:
  Input → Transformer → [CLS] pooling → Dropout → Feedforward → Logits

This module is model-agnostic: any HuggingFace transformer can be used
(RoBERTa, BERT, DeBERTa, ALBERT, etc.).
"""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class TransformerClassifier(nn.Module):
    """
    Text classifier using a pretrained transformer backbone.

    Architecture (from the paper, Section 3):
    - Pretrained transformer encoder
    - CLS token pooling (first token)
    - Dropout (p=0.1)
    - Feedforward layer (tanh activation)
    - Linear classification layer

    Args:
        model_name_or_path: HuggingFace model name or local path.
        num_labels: Number of output classes.
        dropout: Dropout probability (default: 0.1).
        feedforward_width_multiplier: Width of FF layer relative to hidden size.
        num_feedforward_layers: Number of feedforward layers (default: 1).
    """

    def __init__(
        self,
        model_name_or_path: str,
        num_labels: int,
        dropout: float = 0.1,
        feedforward_width_multiplier: int = 1,
        num_feedforward_layers: int = 1,
    ):
        super().__init__()

        self.config = AutoConfig.from_pretrained(model_name_or_path)
        self.encoder = AutoModel.from_pretrained(model_name_or_path)
        hidden_size = self.config.hidden_size
        ff_width = hidden_size * feedforward_width_multiplier

        self.dropout = nn.Dropout(dropout)

        # Build feedforward layers
        ff_layers = []
        input_dim = hidden_size
        for _ in range(num_feedforward_layers):
            ff_layers.extend([
                nn.Linear(input_dim, ff_width),
                nn.Tanh(),
                nn.Dropout(dropout),
            ])
            input_dim = ff_width
        self.feedforward = nn.Sequential(*ff_layers)

        # Classification head
        self.classifier = nn.Linear(input_dim, num_labels)
        self.num_labels = num_labels

        # Initialize classification head
        self._init_weights()

    def _init_weights(self):
        """Initialize the classification head weights."""
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        **kwargs,
    ):
        """
        Forward pass.

        Args:
            input_ids: Token IDs (batch_size, seq_len).
            attention_mask: Attention mask (batch_size, seq_len).
            token_type_ids: Token type IDs (optional).
            labels: Ground-truth labels (batch_size,).

        Returns:
            dict with 'loss', 'logits', 'probs' keys.
        """
        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**encoder_kwargs)

        # CLS pooling: take the first token representation
        cls_output = outputs.last_hidden_state[:, 0, :]

        # Dropout → Feedforward → Classification
        cls_output = self.dropout(cls_output)
        ff_output = self.feedforward(cls_output)
        logits = self.classifier(ff_output)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)

        return {
            "loss": loss,
            "logits": logits,
        }
