"""GPT model: layer norm, GELU, feed-forward, residuals, and the full stack.

The block is pre-norm, which is the GPT-2 arrangement: normalize, transform,
drop out, and add the residual. A final layer norm sits in front of the
vocabulary projection.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from llm_from_scratch.attention import MultiHeadAttention
from llm_from_scratch.config import ModelConfig
from llm_from_scratch.embeddings import TokenAndPositionEmbedding


class LayerNorm(nn.Module):
    """Normalize over the last dimension, then apply a learned scale and shift.

    Variance uses the population formula (divide by N, not N-1), matching
    `torch.nn.LayerNorm` and the GPT-2 checkpoint.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * normalized + self.shift


class GELU(nn.Module):
    """Tanh approximation of GELU used by the original GPT-2 weights.

    This is not the exact erf GELU. The published checkpoint was trained with
    the tanh form, so inference with those weights uses the same nonlinearity.
    """

    def forward(self, x: Tensor) -> Tensor:
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
        return 0.5 * x * (1.0 + torch.tanh(inner))


class FeedForward(nn.Module):
    """Position-wise expansion to 4x width, GELU, then projection back."""

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        hidden = 4 * emb_dim
        self.fc_in = nn.Linear(emb_dim, hidden)
        self.act = GELU()
        self.fc_out = nn.Linear(hidden, emb_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc_out(self.act(self.fc_in(x)))


class TransformerBlock(nn.Module):
    """One pre-norm residual block: causal multi-head attention, then a feed-forward."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = LayerNorm(config.emb_dim)
        self.attn = MultiHeadAttention(
            d_in=config.emb_dim,
            d_out=config.emb_dim,
            num_heads=config.n_heads,
            context_length=config.context_length,
            dropout=config.drop_rate,
            qkv_bias=config.qkv_bias,
        )
        self.ln_2 = LayerNorm(config.emb_dim)
        self.ffn = FeedForward(config.emb_dim)
        self.drop = nn.Dropout(config.drop_rate)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.attn(self.ln_1(x))
        x = residual + self.drop(x)

        residual = x
        x = self.ffn(self.ln_2(x))
        x = residual + self.drop(x)
        return x


class GPTModel(nn.Module):
    """Decoder-only transformer that predicts the next token at every position."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = TokenAndPositionEmbedding(
            config.vocab_size,
            config.context_length,
            config.emb_dim,
            config.drop_rate,
        )
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.ln_f = LayerNorm(config.emb_dim)
        self.out_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)
        self.apply_gpt_init()

    def apply_gpt_init(self) -> None:
        """Gaussian init used by GPT-2, with smaller residual projections.

        Residual output projections are scaled by 1/sqrt(2 * n_layers) so the
        residual stream does not grow with depth at initialization.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, LayerNorm):
                nn.init.ones_(module.scale)
                nn.init.zeros_(module.shift)
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.fc_out.weight, mean=0.0, std=residual_std)

    def tie_embeddings(self) -> None:
        """Share the token embedding and the output projection, as GPT-2 does."""
        self.out_head.weight = self.embed.tok_emb.weight

    def forward_hidden(self, token_ids: Tensor) -> Tensor:
        x = self.embed(token_ids)
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.out_head(self.forward_hidden(token_ids))


def unique_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters of `model`, listed once even if two modules share a tensor."""
    seen: set[int] = set()
    unique: list[nn.Parameter] = []
    for param in model.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        unique.append(param)
    return unique


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    total = 0
    for param in unique_parameters(model):
        if trainable_only and not param.requires_grad:
            continue
        total += param.numel()
    return total
