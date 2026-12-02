"""Sliding-window language-model datasets.

Each input window is paired with the same tokens shifted one position to the
right, so the target at every index is the next token.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


class SlidingWindowDataset(Dataset):
    """Consecutive token windows drawn from one long token stream."""

    def __init__(self, token_ids: list[int], max_length: int, stride: int) -> None:
        if max_length < 1:
            raise ValueError("max_length must be positive")
        if stride < 1:
            raise ValueError("stride must be positive")
        if len(token_ids) <= max_length:
            raise ValueError(
                f"Need more than {max_length} tokens to build a next-token window, "
                f"got {len(token_ids)}."
            )
        inputs: list[Tensor] = []
        targets: list[Tensor] = []
        for start in range(0, len(token_ids) - max_length, stride):
            window = token_ids[start : start + max_length]
            target = token_ids[start + 1 : start + max_length + 1]
            inputs.append(torch.tensor(window, dtype=torch.long))
            targets.append(torch.tensor(target, dtype=torch.long))
        self.inputs = inputs
        self.targets = targets

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.inputs[index], self.targets[index]


def split_token_stream(token_ids: list[int], train_ratio: float, min_length: int) -> tuple[list[int], list[int]]:
    """Split a token stream so both sides can form at least one window."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if len(token_ids) < 2 * min_length:
        raise ValueError(
            f"Need at least {2 * min_length} tokens to split into train and validation, "
            f"got {len(token_ids)}."
        )
    split = int(len(token_ids) * train_ratio)
    split = max(min_length, min(split, len(token_ids) - min_length))
    return token_ids[:split], token_ids[split:]


def make_pretrain_loaders(
    text: str,
    tokenizer,
    context_length: int,
    stride: int,
    batch_size: int,
    train_ratio: float = 0.9,
) -> tuple[DataLoader, DataLoader, int, int]:
    """Tokenize `text` and return shuffled train and sequential validation loaders.

    The split is on tokens, so a window never crosses from train into validation.
    Returns the loaders and the two token counts.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    token_ids = tokenizer.encode(text)
    train_ids, val_ids = split_token_stream(token_ids, train_ratio, context_length + 1)
    train_ds = SlidingWindowDataset(train_ids, context_length, stride)
    val_ds = SlidingWindowDataset(val_ids, context_length, stride)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    return train_loader, val_loader, len(train_ids), len(val_ids)
