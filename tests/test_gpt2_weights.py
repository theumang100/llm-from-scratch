import torch
from dataclasses import replace

from llm_from_scratch.config import ModelConfig
from llm_from_scratch.gpt2_weights import load_hf_gpt2_weights
from llm_from_scratch.model import GPTModel


def _config() -> ModelConfig:
    return ModelConfig(
        vocab_size=20,
        context_length=8,
        emb_dim=8,
        n_heads=2,
        n_layers=2,
        drop_rate=0.0,
        qkv_bias=True,
    )


def _fake_checkpoint(config: ModelConfig) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(123)

    def draw(*shape):
        return torch.randn(*shape, generator=generator)

    tensors = {
        "wte.weight": draw(config.vocab_size, config.emb_dim),
        "wpe.weight": draw(config.context_length, config.emb_dim),
        "ln_f.weight": draw(config.emb_dim),
        "ln_f.bias": draw(config.emb_dim),
    }
    for index in range(config.n_layers):
        prefix = f"h.{index}."
        tensors[prefix + "ln_1.weight"] = draw(config.emb_dim)
        tensors[prefix + "ln_1.bias"] = draw(config.emb_dim)
        tensors[prefix + "ln_2.weight"] = draw(config.emb_dim)
        tensors[prefix + "ln_2.bias"] = draw(config.emb_dim)
        tensors[prefix + "attn.c_attn.weight"] = draw(config.emb_dim, 3 * config.emb_dim)
        tensors[prefix + "attn.c_attn.bias"] = draw(3 * config.emb_dim)
        tensors[prefix + "attn.c_proj.weight"] = draw(config.emb_dim, config.emb_dim)
        tensors[prefix + "attn.c_proj.bias"] = draw(config.emb_dim)
        tensors[prefix + "attn.bias"] = draw(1, 1, config.context_length, config.context_length)
        tensors[prefix + "mlp.c_fc.weight"] = draw(config.emb_dim, 4 * config.emb_dim)
        tensors[prefix + "mlp.c_fc.bias"] = draw(4 * config.emb_dim)
        tensors[prefix + "mlp.c_proj.weight"] = draw(4 * config.emb_dim, config.emb_dim)
        tensors[prefix + "mlp.c_proj.bias"] = draw(config.emb_dim)
    return tensors


def test_weight_mapping_transposes_and_splits_qkv():
    config = _config()
    tensors = _fake_checkpoint(config)
    model = GPTModel(config)
    load_hf_gpt2_weights(model, tensors, tie_embeddings=False)
    block = model.blocks[0]
    query_w, key_w, value_w = tensors["h.0.attn.c_attn.weight"].chunk(3, dim=1)
    query_b, key_b, value_b = tensors["h.0.attn.c_attn.bias"].chunk(3, dim=0)
    torch.testing.assert_close(block.attn.W_query.weight, query_w.T)
    torch.testing.assert_close(block.attn.W_key.weight, key_w.T)
    torch.testing.assert_close(block.attn.W_value.weight, value_w.T)
    torch.testing.assert_close(block.attn.W_query.bias, query_b)
    torch.testing.assert_close(block.attn.W_key.bias, key_b)
    torch.testing.assert_close(block.attn.W_value.bias, value_b)
    torch.testing.assert_close(block.attn.out_proj.weight, tensors["h.0.attn.c_proj.weight"].T)
    torch.testing.assert_close(block.attn.out_proj.bias, tensors["h.0.attn.c_proj.bias"])
    torch.testing.assert_close(block.ffn.fc_in.weight, tensors["h.0.mlp.c_fc.weight"].T)
    torch.testing.assert_close(block.ffn.fc_out.weight, tensors["h.0.mlp.c_proj.weight"].T)
    torch.testing.assert_close(block.ffn.fc_in.bias, tensors["h.0.mlp.c_fc.bias"])
    torch.testing.assert_close(block.ln_1.scale, tensors["h.0.ln_1.weight"])
    torch.testing.assert_close(block.ln_1.shift, tensors["h.0.ln_1.bias"])
    torch.testing.assert_close(block.ln_2.scale, tensors["h.0.ln_2.weight"])
    torch.testing.assert_close(model.ln_f.scale, tensors["ln_f.weight"])
    torch.testing.assert_close(model.ln_f.shift, tensors["ln_f.bias"])
    torch.testing.assert_close(model.embed.tok_emb.weight, tensors["wte.weight"])
    torch.testing.assert_close(model.embed.pos_emb.weight, tensors["wpe.weight"])
    torch.testing.assert_close(model.out_head.weight, tensors["wte.weight"])
    assert model.out_head.weight.data_ptr() != model.embed.tok_emb.weight.data_ptr()
    logits = model(torch.randint(0, config.vocab_size, (2, 4)))
    assert torch.isfinite(logits).all()


def test_prefix_is_stripped_and_embeddings_can_be_tied():
    config = _config()
    tensors = _fake_checkpoint(config)
    prefixed = {f"transformer.{key}": value for key, value in tensors.items()}
    prefixed["lm_head.weight"] = torch.randn_like(tensors["wte.weight"])
    model = GPTModel(config)
    load_hf_gpt2_weights(model, prefixed, tie_embeddings=True)
    assert model.out_head.weight is model.embed.tok_emb.weight
    torch.testing.assert_close(model.embed.tok_emb.weight, tensors["wte.weight"])


def test_qkv_bias_required_and_shapes_checked():
    config = _config()
    tensors = _fake_checkpoint(config)
    plain = GPTModel(replace(config, qkv_bias=False))
    try:
        load_hf_gpt2_weights(plain, tensors)
    except ValueError as exc:
        assert "qkv_bias" in str(exc)
    else:
        raise AssertionError("expected ValueError")

    broken = dict(tensors)
    broken["wte.weight"] = torch.randn(config.vocab_size, config.emb_dim + 1)
    try:
        load_hf_gpt2_weights(GPTModel(config), broken, tie_embeddings=False)
    except ValueError as exc:
        assert "shape mismatch" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_missing_layer_is_rejected():
    config = _config()
    tensors = _fake_checkpoint(config)
    short = {key: value for key, value in tensors.items() if not key.startswith("h.1.")}
    try:
        load_hf_gpt2_weights(GPTModel(config), short)
    except ValueError as exc:
        assert "layers" in str(exc)
    else:
        raise AssertionError("expected ValueError")
