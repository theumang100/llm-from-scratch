import math

import torch
from torch.nn import functional as F

from llm_from_scratch.config import ModelConfig, gpt2_config, tiny_config
from llm_from_scratch.embeddings import sinusoidal_position_encoding
from llm_from_scratch.model import GELU, GPTModel, LayerNorm, count_parameters


def test_config_rejects_uneven_heads():
    try:
        ModelConfig(emb_dim=30, n_heads=4)
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_gpt2_and_tiny_presets():
    small = gpt2_config("124M")
    assert (small.emb_dim, small.n_heads, small.n_layers, small.qkv_bias) == (768, 12, 12, True)
    medium = gpt2_config("355M")
    assert (medium.emb_dim, medium.n_heads, medium.n_layers) == (1024, 16, 24)
    assert gpt2_config("774M").n_layers == 36
    assert gpt2_config("1558M").n_heads == 25
    tiny = tiny_config()
    assert tiny.vocab_size == 50257
    assert tiny.context_length == 32


def test_layernorm_matches_pytorch():
    torch.manual_seed(0)
    layer = LayerNorm(8)
    x = torch.randn(2, 3, 8)
    with torch.no_grad():
        layer.scale.normal_(1.0, 0.1)
        layer.shift.normal_(0.0, 0.1)
    y = layer(x)
    reference = F.layer_norm(x, (8,), weight=layer.scale, bias=layer.shift, eps=layer.eps)
    torch.testing.assert_close(y, reference)


def test_gelu_tanh_approximation_values():
    activation = GELU()
    zero = activation(torch.tensor(0.0))
    assert torch.allclose(zero, torch.tensor(0.0))
    one = float(activation(torch.tensor(1.0)))
    expected = 0.5 * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (1.0 + 0.044715)))
    assert math.isclose(one, expected, rel_tol=1e-6)


def test_forward_shape_and_context_limit(tiny_model, tiny_config):
    logits = tiny_model(torch.randint(0, tiny_config.vocab_size, (4, 9)))
    assert logits.shape == (4, 9, tiny_config.vocab_size)
    try:
        tiny_model(torch.randint(0, tiny_config.vocab_size, (1, tiny_config.context_length + 1)))
    except ValueError as exc:
        assert "context length" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_position_changes_identical_tokens(tiny_model):
    tiny_model.eval()
    tokens = torch.tensor([[4, 4, 4, 4]])
    hidden = tiny_model.forward_hidden(tokens)
    assert not torch.allclose(hidden[0, 0], hidden[0, 1])


def test_parameter_count_is_stable():
    config = ModelConfig(
        vocab_size=100,
        context_length=16,
        emb_dim=32,
        n_heads=4,
        n_layers=2,
        drop_rate=0.0,
        qkv_bias=False,
    )
    model = GPTModel(config)
    assert count_parameters(model) == 32_192
    biased = GPTModel(
        ModelConfig(
            vocab_size=100,
            context_length=16,
            emb_dim=32,
            n_heads=4,
            n_layers=2,
            drop_rate=0.0,
            qkv_bias=True,
        )
    )
    assert count_parameters(biased) == 32_192 + 192


def test_residual_init_is_smaller_than_other_linears():
    config = ModelConfig(vocab_size=50, context_length=8, emb_dim=16, n_heads=2, n_layers=4, drop_rate=0.0)
    model = GPTModel(config)
    residual_std = float(model.blocks[0].attn.out_proj.weight.detach().std())
    other_std = float(model.blocks[0].attn.W_query.weight.detach().std())
    assert residual_std < other_std


def test_sinusoidal_positions_differ():
    encoding = sinusoidal_position_encoding(6, 8)
    assert encoding.shape == (6, 8)
    assert not torch.allclose(encoding[0], encoding[1])
    assert torch.allclose(encoding[0, 0::2], torch.zeros(4), atol=1e-6)


def test_tie_embeddings_shares_storage(tiny_model):
    tiny_model.tie_embeddings()
    assert tiny_model.out_head.weight is tiny_model.embed.tok_emb.weight
    assert count_parameters(tiny_model) < 32_192
