"""Token embeddings and position embeddings.

GPT uses learned vectors for both. The sinusoidal encoding below is the
original transformer alternative, kept here so the two ideas can be compared.
The model itself always uses the learned tables.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class TokenAndPositionEmbedding(nn.Module):
    """Sum a token vector and a learned position vector, then drop out."""

    def __init__(self, vocab_size: int, context_length: int, emb_dim: int, drop_rate: float) -> None:
        super().__init__()
        self.context_length = context_length
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)
        self.drop = nn.Dropout(drop_rate)

    def forward(self, token_ids: Tensor) -> Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token ids must have shape (batch, sequence)")
        seq_len = token_ids.shape[1]
        if seq_len > self.context_length:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds the model context length "
                f"{self.context_length}."
            )
        positions = torch.arange(seq_len, device=token_ids.device)
        return self.drop(self.tok_emb(token_ids) + self.pos_emb(positions))


def sinusoidal_position_encoding(seq_len: int, dim: int, device: torch.device | None = None) -> Tensor:
    """Absolute sinusoids of shape (seq_len, dim), as in the original transformer."""
    if dim % 2 != 0:
        raise ValueError("sinusoidal encoding expects an even dimension")
    position = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10_000.0) / dim)
    )
    encoding = torch.zeros(seq_len, dim, device=device)
    encoding[:, 0::2] = torch.sin(position * div)
    encoding[:, 1::2] = torch.cos(position * div)
    return encoding
