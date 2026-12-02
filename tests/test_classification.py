import torch

from llm_from_scratch.classification import (
    GPTForClassification,
    classification_accuracy,
    classification_loss,
    majority_baseline,
    parse_sms_collection,
    stratified_split,
)
from llm_from_scratch.config import ModelConfig
from llm_from_scratch.model import GPTModel
from llm_from_scratch.tokenizer import GPT2Tokenizer


def test_parse_sms_and_split():
    text = "ham\thello there\nspam\twin a prize\nham\tok\nspam\tclick now\nignored line\n"
    rows = parse_sms_collection(text)
    assert rows == [("hello there", 0), ("win a prize", 1), ("ok", 0), ("click now", 1)]
    train, val, test = stratified_split(rows, val_ratio=0.25, test_ratio=0.25, seed=0)
    assert len(train) + len(val) + len(test) == 4
    assert majority_baseline([("a", 0), ("b", 0), ("c", 1)]) == 2 / 3


def test_classifier_uses_last_token_and_can_overfit():
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=40, context_length=6, emb_dim=32, n_heads=4, n_layers=1, drop_rate=0.0)
    model = GPTForClassification(GPTModel(config), num_classes=2)
    inputs = torch.randint(0, 40, (6, 6))
    labels = torch.tensor([0, 1, 0, 1, 0, 1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-2)
    start = float(classification_loss(model, inputs, labels).detach())
    for _ in range(40):
        optimizer.zero_grad()
        loss = classification_loss(model, inputs, labels)
        loss.backward()
        optimizer.step()
    end = float(classification_loss(model, inputs, labels).detach())
    assert end < start

    class _Loader:
        def __iter__(self):
            yield inputs, labels

    accuracy = classification_accuracy(model, _Loader(), torch.device("cpu"))
    assert accuracy == 1.0


def test_text_dataset_pads_and_truncates():
    from llm_from_scratch.classification import TextClassificationDataset

    tokenizer = GPT2Tokenizer()
    rows = [("hi", 0), ("this message is a bit longer than two tokens", 1)]
    dataset = TextClassificationDataset(rows, tokenizer, max_length=4)
    first, label = dataset[0]
    assert label.item() == 0
    assert first.shape == (4,)
    assert first[-1].item() == tokenizer.eos_id
    second, _ = dataset[1]
    assert second.tolist() == tokenizer.encode(rows[1][0])[:4]
