"""Greedy decoding, temperature scaling, and top-k sampling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


def sample_next_token(
    logits: Tensor,
    temperature: float = 0.0,
    top_k: int | None = None,
) -> Tensor:
    """Pick the next token id for each row of `logits` (batch, vocab).

    Temperature at 0 (or a numerical zero) is greedy argmax. A positive
    temperature divides the logits before the softmax. `top_k` keeps only the
    largest k logits; the rest cannot be sampled.
    """
    if logits.ndim != 2:
        raise ValueError("logits must have shape (batch, vocab)")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")

    scores = logits
    if top_k is not None:
        k = min(top_k, scores.shape[-1])
        top_values, _ = torch.topk(scores, k, dim=-1)
        cutoff = top_values[:, -1].unsqueeze(-1)
        scores = scores.masked_fill(scores < cutoff, float("-inf"))

    if temperature < 1e-8:
        return torch.argmax(scores, dim=-1, keepdim=True)

    probabilities = torch.softmax(scores / temperature, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)


@torch.no_grad()
def generate(
    model: nn.Module,
    token_ids: Tensor,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
) -> Tensor:
    """Append up to `max_new_tokens` ids, attending only to the last context window.

    The caller should put `model` in eval mode so dropout stays off. When every
    row samples `eos_id`, generation stops and that id is not appended. This
    matches the usual single-prompt case: the end marker ends the string
    instead of becoming part of it.
    """
    if token_ids.ndim != 2:
        raise ValueError("token_ids must have shape (batch, sequence)")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if context_length < 1:
        raise ValueError("context_length must be positive")

    idx = token_ids
    for _ in range(max_new_tokens):
        window = idx[:, -context_length:]
        logits = model(window)[:, -1, :]
        next_id = sample_next_token(logits, temperature=temperature, top_k=top_k)
        if eos_id is not None and bool(torch.all(next_id.squeeze(-1) == eos_id)):
            break
        idx = torch.cat((idx, next_id), dim=1)
    return idx


@dataclass
class Generation:
    token_ids: list[int]
    text: str
    completion: str
    prompt_len: int


@torch.no_grad()
def generate_text(
    model: nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 40,
    device: torch.device | None = None,
    stop_at_eos: bool = True,
) -> Generation:
    """Encode `prompt`, sample a continuation, and decode it."""
    was_training = model.training
    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("prompt encoded to zero tokens")
    device = device or next(model.parameters()).device
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    context_length = model.config.context_length
    eos_id = tokenizer.eos_id if stop_at_eos else None
    out = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        context_length=context_length,
        temperature=temperature,
        top_k=top_k,
        eos_id=eos_id,
    )
    if was_training:
        model.train()
    full_ids = out[0].tolist()
    new_ids = full_ids[len(prompt_ids) :]
    return Generation(
        token_ids=full_ids,
        text=tokenizer.decode(full_ids),
        completion=tokenizer.decode(new_ids),
        prompt_len=len(prompt_ids),
    )
