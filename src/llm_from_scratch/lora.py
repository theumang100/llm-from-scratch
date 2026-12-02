"""Low-rank adaptation for linear layers.

A frozen linear map `y = W x` gains a trainable update `(alpha / r) B A x`,
with `A` shaped `(r, in)` and `B` shaped `(out, r)`. `B` starts at zero, so
the adapted layer matches the original layer until training moves it. The
default targets are the attention query and value projections.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    """Frozen `nn.Linear` plus a low-rank residual."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        if alpha <= 0:
            raise ValueError("LoRA alpha must be positive")
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        update = (x @ self.A.transpose(0, 1)) @ self.B.transpose(0, 1)
        return self.base(x) + update * self.scaling


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_names: tuple[str, ...] = ("W_query", "W_value"),
) -> list[str]:
    """Freeze `model` and wrap the named linear layers with LoRA adapters.

    Returns the module paths that were wrapped. Call this before creating the
    optimizer so AdamW sees the new matrices.
    """
    matches: list[tuple[nn.Module, str, nn.Linear]] = []
    for module in model.modules():
        for child_name, child in module.named_children():
            if child_name in target_names and isinstance(child, nn.Linear):
                matches.append((module, child_name, child))
    if not matches:
        raise ValueError(
            f"no linear layers named {target_names} were found. "
            "Apply LoRA to a GPT model before replacing those layers."
        )
    for param in model.parameters():
        param.requires_grad_(False)
    replaced: list[str] = []
    for module, child_name, child in matches:
        setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
        prefix = module.__class__.__name__
        replaced.append(f"{prefix}.{child_name}")
    return replaced


def lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Only the trainable LoRA matrices, for a small adapter checkpoint."""
    return {name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}


@torch.no_grad()
def merge_lora_(model: nn.Module) -> int:
    """Fold every adapter into its base weight and replace it with a plain linear layer.

    After merging, the forward pass no longer depends on the adapter modules.
    Returns the number of layers merged.
    """
    merged = 0
    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if not isinstance(child, LoRALinear):
                continue
            linear = nn.Linear(
                child.base.in_features,
                child.base.out_features,
                bias=child.base.bias is not None,
                device=child.base.weight.device,
                dtype=child.base.weight.dtype,
            )
            delta = (child.B @ child.A) * child.scaling
            linear.weight.copy_(child.base.weight + delta)
            if linear.bias is not None and child.base.bias is not None:
                linear.bias.copy_(child.base.bias)
            setattr(module, child_name, linear)
            merged += 1
    return merged
