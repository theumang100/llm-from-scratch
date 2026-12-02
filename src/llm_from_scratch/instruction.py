"""Alpaca-style instruction fine-tuning and a lexical evaluation score.

Each example is a prompt (instruction, optional input, and a response cue)
followed by the target response and an end-of-text token. The loss is applied
only to the response and that end token. Later pad positions, which reuse the
same end-of-text id in the GPT-2 vocabulary, are ignored.

The score used at evaluation time is token-overlap F1 between the generated
completion and the reference response. It is a lexical check that runs offline.
It is not a preference judgment.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from llm_from_scratch.train import IGNORE_INDEX

PROMPT_HEADER = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)


def format_prompt(example: dict) -> str:
    """Build the user-facing prompt, ending at the response cue."""
    if "instruction" not in example:
        raise ValueError("instruction example must include an 'instruction' field")
    instruction = str(example["instruction"]).strip()
    optional = str(example.get("input") or "").strip()
    lines = [PROMPT_HEADER, "", "### Instruction:", instruction]
    if optional:
        lines.extend(["", "### Input:", optional])
    lines.extend(["", "### Response:", ""])
    return "\n".join(lines)


@dataclass
class EncodedInstruction:
    token_ids: list[int]
    prompt_len: int


def encode_instruction(example: dict, tokenizer) -> EncodedInstruction:
    """Encode prompt and response separately so the mask boundary is exact."""
    if "output" not in example:
        raise ValueError("instruction example must include an 'output' field")
    prompt = format_prompt(example)
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(str(example["output"]).strip())
    return EncodedInstruction(
        token_ids=prompt_ids + response_ids + [tokenizer.eos_id],
        prompt_len=len(prompt_ids),
    )


class InstructionDataset(Dataset):
    def __init__(self, examples: list[dict], tokenizer) -> None:
        if not examples:
            raise ValueError("instruction dataset is empty")
        self.items = [encode_instruction(example, tokenizer) for example in examples]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> EncodedInstruction:
        return self.items[index]


def collate_instructions(
    batch: list[EncodedInstruction],
    pad_id: int,
    ignore_index: int = IGNORE_INDEX,
    max_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch, shift it by one, and ignore prompt tokens plus extra pads.

    The first end-of-text id after the prompt is a real target, so the model
    learns to stop. Further copies introduced by padding are ignored. When the
    end id and the pad id are the same, which they are for GPT-2, the first
    pad-valued target is kept and the rest are ignored.
    """
    sequences: list[list[int]] = []
    prompt_lengths: list[int] = []
    for item in batch:
        ids = list(item.token_ids)
        prompt_len = item.prompt_len
        if max_length is not None:
            if max_length < 2:
                raise ValueError("max_length must be at least 2")
            ids = ids[:max_length]
            prompt_len = min(prompt_len, len(ids))
        if len(ids) < 2:
            raise ValueError("each instruction sequence needs at least 2 tokens")
        sequences.append(ids)
        prompt_lengths.append(prompt_len)

    width = max(len(ids) for ids in sequences)
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    for ids, prompt_len in zip(sequences, prompt_lengths):
        padded = ids + [pad_id] * (width - len(ids))
        target: list[int] = []
        kept_end = False
        for offset, token in enumerate(padded[1:]):
            token_index = offset + 1
            if token_index < prompt_len:
                target.append(ignore_index)
            elif token == pad_id:
                if not kept_end:
                    target.append(token)
                    kept_end = True
                else:
                    target.append(ignore_index)
            else:
                target.append(token)
        inputs.append(padded[:-1])
        targets.append(target)
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


def make_instruction_loader(
    examples: list[dict],
    tokenizer,
    batch_size: int,
    shuffle: bool,
    max_length: int | None = None,
) -> DataLoader:
    dataset = InstructionDataset(examples, tokenizer)

    def _collate(batch: list[EncodedInstruction]):
        return collate_instructions(batch, pad_id=tokenizer.eos_id, max_length=max_length)

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_collate)


def load_instruction_file(path: Path | str) -> list[dict]:
    """Load a JSON list of objects with `instruction`, `output`, and optional `input`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("examples", data.get("data"))
    if not isinstance(data, list):
        raise ValueError("instruction file must be a JSON list of objects")
    cleaned: list[dict] = []
    for index, row in enumerate(data):
        if not isinstance(row, dict) or "instruction" not in row or "output" not in row:
            raise ValueError(f"example {index} needs 'instruction' and 'output'")
        cleaned.append(
            {
                "instruction": row["instruction"],
                "input": row.get("input") or "",
                "output": row["output"],
            }
        )
    if not cleaned:
        raise ValueError("instruction file is empty")
    return cleaned


def split_examples(examples: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")
    items = list(examples)
    random.Random(seed).shuffle(items)
    if len(items) < 2 or val_ratio == 0:
        return items, []
    n_val = max(1, int(round(len(items) * val_ratio)))
    n_val = min(n_val, len(items) - 1)
    return items[n_val:], items[:n_val]


def lexical_f1(prediction: str, reference: str) -> float:
    """Whitespace-token F1 after lowercasing. Empty strings score 0."""
    predicted = prediction.lower().split()
    reference_tokens = reference.lower().split()
    if not predicted or not reference_tokens:
        return 0.0
    overlap = sum((Counter(predicted) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


@torch.no_grad()
def evaluate_instructions(
    model,
    tokenizer,
    examples: list[dict],
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int | None = None,
    device: torch.device | None = None,
) -> dict:
    """Generate a completion for each example and average lexical F1 and exact match."""
    from llm_from_scratch.generation import generate_text

    if not examples:
        return {"n": 0, "lexical_f1": float("nan"), "exact_match": float("nan"), "rows": []}
    rows = []
    f1_total = 0.0
    exact = 0
    for example in examples:
        prompt = format_prompt(example)
        generated = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )
        completion = generated.completion.strip()
        reference = str(example["output"]).strip()
        score = lexical_f1(completion, reference)
        match = int(completion.lower() == reference.lower())
        f1_total += score
        exact += match
        rows.append(
            {
                "instruction": example["instruction"],
                "reference": reference,
                "completion": completion,
                "lexical_f1": score,
                "exact_match": match,
            }
        )
    n = len(rows)
    return {
        "n": n,
        "lexical_f1": f1_total / n,
        "exact_match": exact / n,
        "rows": rows,
    }
