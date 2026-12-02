"""Fine-tune a GPT as a classifier.

The sequence representation is the final position. With a causal mask that
position can attend to every token in the window, so a linear head on top of
it is enough to score the whole text. Padding is on the right with the
end-of-text id, which is the same convention used for variable-length inputs.
"""

from __future__ import annotations

import random
import zipfile
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from llm_from_scratch.corpus import download
from llm_from_scratch.model import GPTModel

SMS_URLS = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
)

LABEL_NAMES = ("ham", "spam")


class GPTForClassification(nn.Module):
    """GPT hidden states plus a linear class head on the last token."""

    def __init__(self, gpt: GPTModel, num_classes: int) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.gpt = gpt
        self.config = gpt.config
        self.head = nn.Linear(gpt.config.emb_dim, num_classes)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, token_ids: Tensor) -> Tensor:
        hidden = self.gpt.forward_hidden(token_ids)
        return self.head(hidden[:, -1, :])


def classification_loss(model: nn.Module, inputs: Tensor, targets: Tensor) -> Tensor:
    return F.cross_entropy(model(inputs), targets)


@torch.no_grad()
def classification_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        predictions = model(inputs).argmax(dim=-1)
        correct += int((predictions == targets).sum().item())
        total += int(targets.numel())
    if was_training:
        model.train()
    if total == 0:
        return float("nan")
    return correct / total


class TextClassificationDataset(Dataset):
    """Tokenize texts, truncate or right-pad them to `max_length`, and keep integer labels."""

    def __init__(self, rows: list[tuple[str, int]], tokenizer, max_length: int) -> None:
        if max_length < 1:
            raise ValueError("max_length must be positive")
        self.labels = [label for _, label in rows]
        self.inputs: list[Tensor] = []
        pad_id = tokenizer.eos_id
        for text, _label in rows:
            ids = tokenizer.encode(text)[:max_length]
            if len(ids) < max_length:
                ids = ids + [pad_id] * (max_length - len(ids))
            self.inputs.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.inputs[index], torch.tensor(self.labels[index], dtype=torch.long)


def parse_sms_collection(text: str) -> list[tuple[str, int]]:
    """Parse the UCI SMS Spam Collection (`label<TAB>message`). Spam is class 1."""
    rows: list[tuple[str, int]] = []
    for line in text.splitlines():
        if "\t" not in line:
            continue
        label, message = line.split("\t", 1)
        label = label.strip().lower()
        if label not in {"ham", "spam"}:
            continue
        rows.append((message, 1 if label == "spam" else 0))
    if not rows:
        raise ValueError("no ham/spam rows found in the SMS collection")
    return rows


def download_sms_spam(cache_dir: Path | str = "data/cache") -> list[tuple[str, int]]:
    """Download and parse the UCI SMS Spam Collection. The zip is cached on disk."""
    cache_dir = Path(cache_dir)
    extracted = cache_dir / "sms" / "SMSSpamCollection"
    if not extracted.exists():
        zip_path = cache_dir / "sms" / "smsspamcollection.zip"
        last_error: Exception | None = None
        for url in SMS_URLS:
            try:
                download(url, zip_path)
                last_error = None
                break
            except (OSError, RuntimeError) as exc:
                last_error = exc
        if not zip_path.exists():
            raise RuntimeError(f"could not download the SMS Spam Collection ({last_error})")
        with zipfile.ZipFile(zip_path) as archive:
            member = next(
                (name for name in archive.namelist() if name.rstrip("/").endswith("SMSSpamCollection")),
                None,
            )
            if member is None:
                raise RuntimeError("SMS zip does not contain SMSSpamCollection")
            extracted.parent.mkdir(parents=True, exist_ok=True)
            extracted.write_bytes(archive.read(member))
    return parse_sms_collection(extracted.read_text(encoding="utf-8", errors="replace"))


def stratified_split(
    rows: list[tuple[str, int]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list, list, list]:
    """Split each class separately so ham and spam keep their proportions."""
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to less than 1")
    by_label: dict[int, list] = {}
    for row in rows:
        by_label.setdefault(row[1], []).append(row)
    rng = random.Random(seed)
    train: list = []
    val: list = []
    test: list = []
    for label_rows in by_label.values():
        rng.shuffle(label_rows)
        n_test = int(len(label_rows) * test_ratio)
        n_val = int(len(label_rows) * val_ratio)
        test.extend(label_rows[:n_test])
        val.extend(label_rows[n_test : n_test + n_val])
        train.extend(label_rows[n_test + n_val :])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def majority_baseline(rows: list[tuple[str, int]]) -> float:
    """Accuracy of always predicting the most common label in `rows`."""
    if not rows:
        return float("nan")
    counts: dict[int, int] = {}
    for _text, label in rows:
        counts[label] = counts.get(label, 0) + 1
    return max(counts.values()) / len(rows)


def make_classification_loader(rows, tokenizer, max_length: int, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TextClassificationDataset(rows, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle and len(dataset) >= batch_size,
    )


@torch.no_grad()
def predict_label(model: GPTForClassification, tokenizer, text: str, max_length: int, device: torch.device) -> tuple[str, float]:
    """Return the predicted label name and the probability of that class."""
    was_training = model.training
    model.eval()
    dataset = TextClassificationDataset([(text, 0)], tokenizer, max_length)
    inputs = dataset[0][0].unsqueeze(0).to(device)
    probabilities = torch.softmax(model(inputs), dim=-1)[0]
    index = int(probabilities.argmax().item())
    if was_training:
        model.train()
    name = LABEL_NAMES[index] if index < len(LABEL_NAMES) else str(index)
    return name, float(probabilities[index].item())
