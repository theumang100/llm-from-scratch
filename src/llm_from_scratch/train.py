"""Next-token loss, perplexity, the training loop, and checkpoints."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from llm_from_scratch.model import unique_parameters

IGNORE_INDEX = -100


def sequence_loss(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy of next-token logits. Targets equal to -100 are ignored."""
    logits = model(inputs)
    valid = targets != IGNORE_INDEX
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def perplexity(mean_loss: float) -> float:
    """exp(loss). Very large losses are reported as infinity instead of overflowing."""
    if math.isnan(mean_loss) or mean_loss > 50:
        return float("inf")
    return math.exp(mean_loss)


@torch.no_grad()
def mean_loss(
    model: nn.Module,
    loader,
    device: torch.device,
    loss_fn=sequence_loss,
    max_batches: int | None = None,
) -> float:
    """Average `loss_fn` over up to `max_batches` batches, in eval mode."""
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    for batch_index, (inputs, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        loss = loss_fn(model, inputs.to(device), targets.to(device))
        total += float(loss.item())
        count += 1
    if was_training:
        model.train()
    if count == 0:
        return float("nan")
    return total / count


def format_record(record: dict) -> str:
    val_loss = record.get("val_loss")
    if val_loss is None or (isinstance(val_loss, float) and math.isnan(val_loss)):
        val_text = "n/a"
    else:
        val_text = f"{val_loss:.3f}"
    train_loss = record["train_loss"]
    pieces = [
        f"step {record['step']:4d}",
        f"train {train_loss:.3f}",
        f"val {val_text}",
        f"ppl {perplexity(train_loss):.2f}",
    ]
    if "val_accuracy" in record and record["val_accuracy"] is not None:
        pieces.append(f"val_acc {record['val_accuracy']:.3f}")
    return "  ".join(pieces)


def adamw(model: nn.Module, lr: float, weight_decay: float = 0.1) -> torch.optim.Optimizer:
    """AdamW over the unique trainable parameters."""
    params = [param for param in unique_parameters(model) if param.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def run_training(
    model: nn.Module,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_fn=sequence_loss,
    epochs: int = 1,
    max_steps: int | None = None,
    eval_every: int = 10,
    eval_batches: int | None = 8,
    grad_clip: float | None = 1.0,
    metric_fn=None,
    verbose: bool = True,
) -> list[dict]:
    """Train `model` and return loss records, including a step-0 baseline.

    Reported losses are averages over `eval_batches` batches in eval mode, so
    dropout does not make the numbers jump. `metric_fn(model, loader, device)`
    is optional and is recorded as `val_accuracy` when a validation loader exists.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")

    history: list[dict] = []

    def snapshot(step: int) -> None:
        record = {
            "step": step,
            "train_loss": mean_loss(model, train_loader, device, loss_fn, eval_batches),
            "val_loss": None
            if val_loader is None
            else mean_loss(model, val_loader, device, loss_fn, eval_batches),
        }
        if metric_fn is not None and val_loader is not None:
            record["val_accuracy"] = float(metric_fn(model, val_loader, device))
        history.append(record)
        if verbose:
            print(format_record(record), flush=True)

    snapshot(0)
    model.train()
    step = 0
    stop = False
    for _epoch in range(epochs):
        for inputs, targets in train_loader:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, inputs.to(device), targets.to(device))
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                trainable = [param for param in unique_parameters(model) if param.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            step += 1
            if eval_every and step % eval_every == 0:
                snapshot(step)
            if max_steps is not None and step >= max_steps:
                stop = True
                break
        if stop:
            break
    if history[-1]["step"] != step:
        snapshot(step)
    return history


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict | None = None,
) -> Path:
    """Save weights, the model's config when it has one, and optional metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {"model_state_dict": model.state_dict()}
    config = getattr(model, "config", None)
    if config is None and hasattr(model, "gpt"):
        config = getattr(model.gpt, "config", None)
    if config is not None and hasattr(config, "to_dict"):
        payload["config"] = config.to_dict()
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
    return path


def load_checkpoint(path: Path | str, map_location: str | torch.device = "cpu") -> dict:
    """Load a checkpoint written by `save_checkpoint`."""
    try:
        return torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(Path(path), map_location=map_location)
