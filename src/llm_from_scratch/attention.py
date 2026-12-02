"""Self-attention, causal masking, dropout, and multi-head attention.

The model uses `MultiHeadAttention`. The single-head classes are the same
mechanism with the pieces separated, so each idea can be checked on its own.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def input_attention_weights(inputs: Tensor) -> Tensor:
    """Softmax weights when each vector is used as both a query and a key.

    `inputs` has shape (seq, dim) or (batch, seq, dim). There are no learned
    projections: this is only the normalized dot-product pattern.
    """
    scores = inputs @ inputs.transpose(-2, -1)
    return torch.softmax(scores / math.sqrt(inputs.shape[-1]), dim=-1)


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
    dropout: nn.Dropout | None = None,
) -> tuple[Tensor, Tensor]:
    """Mix values with scaled dot-product attention.

    `query`, `key`, and `value` share a leading batch shape and end in
    (sequence, dim). A boolean `mask` broadcasts over the score matrix;
    True means "block this pair". Returns the mixed values and the weights
    actually applied (after dropout, when dropout is supplied).
    """
    scores = (query @ key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ value, weights


def _causal_mask(context_length: int) -> Tensor:
    """True above the diagonal: position i may not read positions after i."""
    return torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)


class SelfAttention(nn.Module):
    """Single-head self-attention with learned Q, K, and V projections."""

    def __init__(self, d_in: int, d_out: int, qkv_bias: bool = False) -> None:
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x: Tensor, return_weights: bool = False):
        context, weights = scaled_dot_product_attention(
            self.W_query(x), self.W_key(x), self.W_value(x)
        )
        if return_weights:
            return context, weights
        return context


class CausalSelfAttention(nn.Module):
    """Single-head self-attention that hides future tokens and drops weights."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        self.context_length = context_length
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("causal_mask", _causal_mask(context_length), persistent=False)

    def forward(self, x: Tensor, return_weights: bool = False):
        seq_len = x.shape[1]
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context length {self.context_length}."
            )
        context, weights = scaled_dot_product_attention(
            self.W_query(x),
            self.W_key(x),
            self.W_value(x),
            mask=self.causal_mask[:seq_len, :seq_len],
            dropout=self.dropout,
        )
        if return_weights:
            return context, weights
        return context


class MultiHeadAttention(nn.Module):
    """Causal multi-head attention with one fused projection per role.

    The input is projected once, split across heads, attended in parallel,
    concatenated, and mixed with an output projection. Dropout is applied to
    the attention weights.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_heads: int,
        context_length: int,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        if d_out % num_heads != 0:
            raise ValueError(f"d_out ({d_out}) must be divisible by num_heads ({num_heads})")
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.context_length = context_length
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("causal_mask", _causal_mask(context_length), persistent=False)

    def _split_heads(self, projected: Tensor) -> Tensor:
        batch, seq_len, _ = projected.shape
        projected = projected.view(batch, seq_len, self.num_heads, self.head_dim)
        return projected.transpose(1, 2)

    def forward(self, x: Tensor, return_weights: bool = False):
        batch, seq_len, _ = x.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context length {self.context_length}."
            )
        queries = self._split_heads(self.W_query(x))
        keys = self._split_heads(self.W_key(x))
        values = self._split_heads(self.W_value(x))
        context, weights = scaled_dot_product_attention(
            queries,
            keys,
            values,
            mask=self.causal_mask[:seq_len, :seq_len],
            dropout=self.dropout,
        )
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, self.d_out)
        context = self.out_proj(context)
        if return_weights:
            return context, weights
        return context
