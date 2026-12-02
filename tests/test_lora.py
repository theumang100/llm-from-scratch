import torch

from llm_from_scratch.config import ModelConfig
from llm_from_scratch.lora import LoRALinear, apply_lora, merge_lora_
from llm_from_scratch.model import GPTModel, count_parameters


def test_lora_starts_as_identity_and_freezes_the_base():
    base = torch.nn.Linear(6, 4)
    adapted = LoRALinear(base, rank=2, alpha=4.0)
    x = torch.randn(3, 6)
    torch.testing.assert_close(adapted(x), base(x))
    assert adapted.base.weight.requires_grad is False
    assert adapted.A.requires_grad and adapted.B.requires_grad
    assert torch.count_nonzero(adapted.B) == 0


def test_apply_lora_trains_only_adapters_and_merge_matches():
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=40, context_length=8, emb_dim=16, n_heads=2, n_layers=2, drop_rate=0.0)
    model = GPTModel(config)
    before = count_parameters(model)
    replaced = apply_lora(model, rank=4, alpha=8.0)
    assert len(replaced) == config.n_layers * 2
    trainable = count_parameters(model, trainable_only=True)
    # Query and value in each block: two matrices of shape (r, dim) and (dim, r).
    assert trainable == config.n_layers * 2 * (4 * config.emb_dim + config.emb_dim * 4)
    assert trainable < before
    model.eval()
    tokens = torch.randint(0, 40, (2, 5))
    reference = model(tokens)
    merged = merge_lora_(model)
    assert merged == len(replaced)
    torch.testing.assert_close(model(tokens), reference, atol=1e-5, rtol=1e-5)
    # Merged layers are plain linears again, so adapters can be attached once more.
    apply_lora(model, rank=2, alpha=2.0)
