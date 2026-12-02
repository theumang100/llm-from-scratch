import torch
from torch.utils.data import DataLoader, TensorDataset

from llm_from_scratch.config import ModelConfig
from llm_from_scratch.model import GPTModel
from llm_from_scratch.train import (
    load_checkpoint,
    perplexity,
    run_training,
    save_checkpoint,
    sequence_loss,
)


def test_sequence_loss_ignores_masked_targets():
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=20, context_length=4, emb_dim=16, n_heads=2, n_layers=1, drop_rate=0.0)
    model = GPTModel(config)
    inputs = torch.randint(0, 20, (2, 4))
    targets = torch.randint(0, 20, (2, 4))
    masked = targets.clone()
    masked[:, :] = -100
    masked[:, 0] = targets[:, 0]
    full = sequence_loss(model, inputs, targets)
    partial = sequence_loss(model, inputs, masked)
    assert full.ndim == 0 and partial.ndim == 0
    assert not torch.allclose(full, partial)


def test_perplexity_of_known_loss():
    assert abs(perplexity(0.0) - 1.0) < 1e-9
    assert perplexity(80.0) == float("inf")


def test_training_loop_decreases_loss():
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=30, context_length=6, emb_dim=32, n_heads=4, n_layers=1, drop_rate=0.0)
    model = GPTModel(config)
    inputs = torch.randint(0, 30, (8, 6))
    targets = torch.randint(0, 30, (8, 6))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)
    history = run_training(
        model,
        loader,
        loader,
        optimizer,
        torch.device("cpu"),
        epochs=1,
        max_steps=15,
        eval_every=15,
        eval_batches=2,
        verbose=False,
    )
    assert history[0]["step"] == 0
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=25, context_length=5, emb_dim=16, n_heads=2, n_layers=1, drop_rate=0.0)
    model = GPTModel(config)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, extra={"note": "roundtrip"})
    restored = GPTModel(config)
    payload = load_checkpoint(path)
    restored.load_state_dict(payload["model_state_dict"])
    tokens = torch.randint(0, 25, (2, 5))
    torch.testing.assert_close(model(tokens), restored(tokens))
    assert payload["config"]["vocab_size"] == 25
    assert payload["extra"]["note"] == "roundtrip"
