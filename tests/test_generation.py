import torch

from llm_from_scratch.generation import generate, sample_next_token
from llm_from_scratch.model import GPTModel
from llm_from_scratch.config import ModelConfig


def _model():
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=40, context_length=8, emb_dim=16, n_heads=2, n_layers=1, drop_rate=0.0)
    model = GPTModel(config)
    model.eval()
    return model


def test_greedy_sample_is_argmax():
    logits = torch.tensor([[0.1, 2.0, 0.3], [5.0, -1.0, 0.2]])
    chosen = sample_next_token(logits, temperature=0.0, top_k=None)
    assert chosen.view(-1).tolist() == [1, 0]


def test_top_k_one_matches_argmax_under_temperature():
    logits = torch.tensor([[1.0, 5.0, 3.0, 0.1]])
    for seed in range(10):
        torch.manual_seed(seed)
        chosen = sample_next_token(logits, temperature=1.5, top_k=1)
        assert int(chosen.item()) == 1


def test_top_k_excludes_low_logits():
    logits = torch.tensor([[0.0, 10.0, 9.0, -5.0]])
    seen = set()
    for seed in range(30):
        torch.manual_seed(seed)
        seen.add(int(sample_next_token(logits, temperature=1.0, top_k=2).item()))
    assert seen == {1, 2}


def test_generate_grows_the_sequence_and_is_deterministic():
    model = _model()
    start = torch.randint(0, 40, (2, 3))
    torch.manual_seed(0)
    first = generate(model, start, max_new_tokens=5, context_length=8, temperature=0.0)
    torch.manual_seed(1)
    second = generate(model, start, max_new_tokens=5, context_length=8, temperature=0.0)
    assert first.shape == (2, 8)
    assert torch.equal(first[:, :3], start)
    assert torch.equal(first, second)
    assert torch.all((first >= 0) & (first < 40))


def test_generate_can_run_past_the_context_window():
    model = _model()
    start = torch.randint(0, 40, (1, 6))
    out = generate(model, start, max_new_tokens=5, context_length=8, temperature=0.0)
    assert out.shape == (1, 11)


def test_generate_stops_on_eos_without_appending_it():
    model = _model()

    class AlwaysEos(torch.nn.Module):
        def __init__(self, eos_id: int, vocab: int):
            super().__init__()
            self.eos_id = eos_id
            self.vocab = vocab
            self.config = model.config

        def forward(self, token_ids):
            logits = torch.full((token_ids.shape[0], token_ids.shape[1], self.vocab), -20.0)
            logits[:, :, self.eos_id] = 20.0
            return logits

    start = torch.tensor([[1, 2, 3]])
    out = generate(AlwaysEos(7, 40), start, max_new_tokens=6, context_length=8, eos_id=7)
    assert torch.equal(out, start)
