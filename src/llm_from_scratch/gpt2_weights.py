"""Load the published GPT-2 weights into `GPTModel`.

OpenAI released GPT-2 as a TensorFlow checkpoint. The tensors read here are
that same checkpoint as published in the Hugging Face `openai-community/gpt2`
repositories (safetensors conversion). Attention and MLP kernels are stored as
Conv1D weights of shape (in_features, out_features). `nn.Linear` stores
(out_features, in_features), so those matrices are transposed on the way in.
The fused QKV projection is split into three equal blocks in query, key, value
order. Token embeddings are copied into the output head; GPT-2 ties those two
matrices, and this loader can share them as well.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from llm_from_scratch.config import ModelConfig, gpt2_config
from llm_from_scratch.corpus import download
from llm_from_scratch.model import GPTModel

GPT2_REPOS = {
    "124M": "openai-community/gpt2",
    "355M": "openai-community/gpt2-medium",
    "774M": "openai-community/gpt2-large",
    "1558M": "openai-community/gpt2-xl",
}

def download_gpt2_weights(size: str = "124M", cache_dir: Path | str = "data/cache/gpt2") -> Path:
    """Download `model.safetensors` for a published GPT-2 size. Returns the local path."""
    if size not in GPT2_REPOS:
        known = ", ".join(GPT2_REPOS)
        raise ValueError(f"Unknown GPT-2 size {size!r}. Expected one of: {known}.")
    dest = Path(cache_dir) / size / "model.safetensors"
    if dest.exists() and dest.stat().st_size < 1_000_000:
        dest.unlink()
    url = f"https://huggingface.co/{GPT2_REPOS[size]}/resolve/main/model.safetensors"
    download(url, dest, timeout=180)
    if dest.stat().st_size < 1_000_000:
        raise RuntimeError(f"GPT-2 download looks truncated: {dest} is only {dest.stat().st_size} bytes")
    return dest


def read_safetensors(path: Path | str) -> dict[str, Tensor]:
    from safetensors.torch import load_file

    return load_file(str(path))


def _normalize_keys(tensors: dict[str, Tensor]) -> dict[str, Tensor]:
    normalized: dict[str, Tensor] = {}
    for key, value in tensors.items():
        if key.startswith("transformer."):
            key = key[len("transformer.") :]
        # `h.N.attn.bias` is the causal mask buffer. `h.N.attn.c_attn.bias` is a real parameter.
        if key == "lm_head.weight" or key.endswith(".attn.bias") or key.endswith(".attn.masked_bias"):
            continue
        normalized[key] = value
    return normalized


def _copy_into(param: nn.Parameter, values: Tensor, what: str) -> None:
    if values.shape != param.shape:
        raise ValueError(
            f"shape mismatch for {what}: model has {tuple(param.shape)}, checkpoint has {tuple(values.shape)}"
        )
    param.data.copy_(values.to(dtype=param.dtype, device=param.device))


def _linear_weight(conv_weight: Tensor) -> Tensor:
    """Transpose a Conv1D kernel into an `nn.Linear` weight."""
    if conv_weight.ndim != 2:
        raise ValueError(f"expected a 2D Conv1D kernel, got shape {tuple(conv_weight.shape)}")
    return conv_weight.transpose(0, 1).contiguous()


def load_hf_gpt2_weights(
    model: GPTModel,
    tensors: dict[str, Tensor],
    tie_embeddings: bool = True,
) -> GPTModel:
    """Copy a Hugging Face / OpenAI GPT-2 state dict into `model`."""
    if not model.config.qkv_bias:
        raise ValueError(
            "The published GPT-2 checkpoint has query/key/value biases. "
            "Build the model with qkv_bias=True before loading it."
        )
    weights = _normalize_keys(tensors)
    n_layers = model.config.n_layers
    layer_ids = set()
    for key in weights:
        if key.startswith("h."):
            layer_ids.add(int(key.split(".", 2)[1]))
    expected = set(range(n_layers))
    if layer_ids != expected:
        raise ValueError(
            f"checkpoint layers {sorted(layer_ids)} do not match the model's {n_layers} layers"
        )

    required = ["wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias"]
    for index in range(n_layers):
        prefix = f"h.{index}."
        required.extend(
            [
                prefix + "ln_1.weight",
                prefix + "ln_1.bias",
                prefix + "ln_2.weight",
                prefix + "ln_2.bias",
                prefix + "attn.c_attn.weight",
                prefix + "attn.c_attn.bias",
                prefix + "attn.c_proj.weight",
                prefix + "attn.c_proj.bias",
                prefix + "mlp.c_fc.weight",
                prefix + "mlp.c_fc.bias",
                prefix + "mlp.c_proj.weight",
                prefix + "mlp.c_proj.bias",
            ]
        )
    missing = [key for key in required if key not in weights]
    if missing:
        raise ValueError(f"checkpoint is missing {missing[0]} (and {len(missing) - 1} other keys)")

    _copy_into(model.embed.tok_emb.weight, weights["wte.weight"], "token embedding")
    _copy_into(model.embed.pos_emb.weight, weights["wpe.weight"], "position embedding")
    _copy_into(model.ln_f.scale, weights["ln_f.weight"], "final layer norm scale")
    _copy_into(model.ln_f.shift, weights["ln_f.bias"], "final layer norm shift")

    for index, block in enumerate(model.blocks):
        prefix = f"h.{index}."
        q_w, k_w, v_w = weights[prefix + "attn.c_attn.weight"].chunk(3, dim=1)
        q_b, k_b, v_b = weights[prefix + "attn.c_attn.bias"].chunk(3, dim=0)
        _copy_into(block.attn.W_query.weight, _linear_weight(q_w), f"block {index} query weight")
        _copy_into(block.attn.W_key.weight, _linear_weight(k_w), f"block {index} key weight")
        _copy_into(block.attn.W_value.weight, _linear_weight(v_w), f"block {index} value weight")
        _copy_into(block.attn.W_query.bias, q_b, f"block {index} query bias")
        _copy_into(block.attn.W_key.bias, k_b, f"block {index} key bias")
        _copy_into(block.attn.W_value.bias, v_b, f"block {index} value bias")
        _copy_into(
            block.attn.out_proj.weight,
            _linear_weight(weights[prefix + "attn.c_proj.weight"]),
            f"block {index} attention output",
        )
        _copy_into(block.attn.out_proj.bias, weights[prefix + "attn.c_proj.bias"], f"block {index} attention output bias")
        _copy_into(
            block.ffn.fc_in.weight,
            _linear_weight(weights[prefix + "mlp.c_fc.weight"]),
            f"block {index} feed-forward input",
        )
        _copy_into(block.ffn.fc_in.bias, weights[prefix + "mlp.c_fc.bias"], f"block {index} feed-forward input bias")
        _copy_into(
            block.ffn.fc_out.weight,
            _linear_weight(weights[prefix + "mlp.c_proj.weight"]),
            f"block {index} feed-forward output",
        )
        _copy_into(block.ffn.fc_out.bias, weights[prefix + "mlp.c_proj.bias"], f"block {index} feed-forward output bias")
        _copy_into(block.ln_1.scale, weights[prefix + "ln_1.weight"], f"block {index} ln1 scale")
        _copy_into(block.ln_1.shift, weights[prefix + "ln_1.bias"], f"block {index} ln1 shift")
        _copy_into(block.ln_2.scale, weights[prefix + "ln_2.weight"], f"block {index} ln2 scale")
        _copy_into(block.ln_2.shift, weights[prefix + "ln_2.bias"], f"block {index} ln2 shift")

    if tie_embeddings:
        model.tie_embeddings()
    else:
        _copy_into(model.out_head.weight, weights["wte.weight"], "output head")
    return model


def load_pretrained_gpt2(
    size: str = "124M",
    cache_dir: Path | str = "data/cache/gpt2",
    tie_embeddings: bool = True,
    drop_rate: float | None = None,
) -> GPTModel:
    """Build the matching architecture, download weights if needed, and load them."""
    overrides = {} if drop_rate is None else {"drop_rate": drop_rate}
    config: ModelConfig = gpt2_config(size, **overrides)
    model = GPTModel(config)
    path = download_gpt2_weights(size, cache_dir)
    load_hf_gpt2_weights(model, read_safetensors(path), tie_embeddings=tie_embeddings)
    return model
