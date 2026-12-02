import math

import torch

from llm_from_scratch.attention import (
    CausalSelfAttention,
    MultiHeadAttention,
    SelfAttention,
    input_attention_weights,
    scaled_dot_product_attention,
)


def test_input_attention_rows_sum_to_one():
    inputs = torch.randn(5, 8)
    weights = input_attention_weights(inputs)
    assert weights.shape == (5, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(5), atol=1e-5)


def test_scaled_dot_product_mask_blocks_future():
    torch.manual_seed(0)
    query = torch.randn(1, 4, 8)
    key = torch.randn(1, 4, 8)
    value = torch.randn(1, 4, 8)
    mask = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    context, weights = scaled_dot_product_attention(query, key, value, mask=mask)
    assert context.shape == (1, 4, 8)
    assert torch.all(weights[0][mask] == 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 4), atol=1e-5)


def test_self_attention_shape():
    layer = SelfAttention(d_in=8, d_out=12)
    y = layer(torch.randn(2, 5, 8))
    assert y.shape == (2, 5, 12)


def test_causal_attention_hides_future_tokens():
    torch.manual_seed(0)
    layer = CausalSelfAttention(d_in=16, d_out=16, context_length=8, dropout=0.0)
    layer.eval()
    x = torch.randn(2, 6, 16)
    first, weights = layer(x, return_weights=True)
    altered = x.clone()
    altered[:, 4:] = torch.randn(2, 2, 16)
    second = layer(altered)
    torch.testing.assert_close(first[:, :4], second[:, :4])
    assert not torch.allclose(first[:, 4], second[:, 4])
    future = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.count_nonzero(weights * future) == 0
    assert torch.allclose(weights.sum(-1), torch.ones(2, 6), atol=1e-5)


def test_multihead_shape_and_mask():
    torch.manual_seed(0)
    layer = MultiHeadAttention(d_in=32, d_out=32, num_heads=4, context_length=10, dropout=0.0)
    layer.eval()
    y, weights = layer(torch.randn(3, 7, 32), return_weights=True)
    assert y.shape == (3, 7, 32)
    assert weights.shape == (3, 4, 7, 7)
    future = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    assert torch.count_nonzero(weights * future) == 0
    assert torch.allclose(weights.sum(-1), torch.ones(3, 4, 7), atol=1e-5)


def test_multihead_rejects_bad_head_count():
    try:
        MultiHeadAttention(d_in=30, d_out=30, num_heads=4, context_length=4)
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_dropout_is_stochastic_in_train_mode():
    torch.manual_seed(0)
    layer = MultiHeadAttention(d_in=32, d_out=32, num_heads=4, context_length=8, dropout=0.5)
    layer.train()
    x = torch.randn(4, 6, 32)
    torch.manual_seed(1)
    first = layer(x)
    torch.manual_seed(2)
    second = layer(x)
    assert not torch.allclose(first, second)
    layer.eval()
    assert torch.allclose(layer(x), layer(x))


def test_attention_scale_uses_head_dimension():
    query = torch.ones(1, 1, 1, 4)
    key = torch.ones(1, 1, 1, 4)
    value = torch.ones(1, 1, 1, 4)
    _, weights = scaled_dot_product_attention(query, key, value)
    assert math.isclose(float(weights.sum()), 1.0)
