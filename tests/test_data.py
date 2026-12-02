import torch
from torch.utils.data import DataLoader

from llm_from_scratch.data import SlidingWindowDataset, make_pretrain_loaders, split_token_stream
from llm_from_scratch.tokenizer import GPT2Tokenizer


def test_sliding_window_targets_are_shifted():
    tokens = list(range(10))
    dataset = SlidingWindowDataset(tokens, max_length=4, stride=2)
    assert len(dataset) == 3
    first_x, first_y = dataset[0]
    last_x, last_y = dataset[2]
    assert first_x.tolist() == [0, 1, 2, 3]
    assert first_y.tolist() == [1, 2, 3, 4]
    assert last_x.tolist() == [4, 5, 6, 7]
    assert last_y.tolist() == [5, 6, 7, 8]


def test_split_keeps_both_sides_long_enough():
    train_ids, val_ids = split_token_stream(list(range(100)), train_ratio=0.9, min_length=20)
    assert len(train_ids) >= 20
    assert len(val_ids) >= 20
    assert train_ids + val_ids == list(range(100))


def test_pretrain_loader_batches():
    class EchoTokenizer:
        eos_id = 0

        def encode(self, text: str) -> list[int]:
            return [ord(ch) % 50 for ch in text]

    text = "abcdefghijklmnopqrstuvwxyz" * 8
    train_loader, val_loader, n_train, n_val = make_pretrain_loaders(
        text, EchoTokenizer(), context_length=8, stride=4, batch_size=2, train_ratio=0.8
    )
    xb, yb = next(iter(train_loader))
    assert xb.shape == (2, 8)
    assert yb.shape == (2, 8)
    assert n_train + n_val == len(text)
    assert len(val_loader) >= 1


def test_gpt2_tokenizer_roundtrip_and_special_token():
    tokenizer = GPT2Tokenizer()
    assert tokenizer.vocab_size == 50257
    assert tokenizer.eos_id == 50256
    text = "Hello, world."
    assert tokenizer.decode(tokenizer.encode(text)) == text
    ids = tokenizer.encode("Stop.<|endoftext|>")
    assert ids[-1] == tokenizer.eos_id


def test_dataloader_dtype():
    dataset = SlidingWindowDataset([1, 2, 3, 4, 5, 6], max_length=3, stride=1)
    loader = DataLoader(dataset, batch_size=2)
    xb, yb = next(iter(loader))
    assert xb.dtype == torch.long
    assert yb.dtype == torch.long
