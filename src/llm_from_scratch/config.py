"""Model sizes for the from-scratch GPT and the published GPT-2 family."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for one GPT model.

    `qkv_bias` is off for a model trained from scratch. The published GPT-2
    checkpoints store biases on the fused query/key/value projection, so
    loading those weights requires `qkv_bias=True`.
    """

    vocab_size: int = 50_257
    context_length: int = 1024
    emb_dim: int = 768
    n_heads: int = 12
    n_layers: int = 12
    drop_rate: float = 0.1
    qkv_bias: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        if self.context_length < 1:
            raise ValueError("context_length must be positive")
        if self.emb_dim < 1:
            raise ValueError("emb_dim must be positive")
        if self.n_heads < 1:
            raise ValueError("n_heads must be positive")
        if self.emb_dim % self.n_heads != 0:
            raise ValueError(
                f"emb_dim ({self.emb_dim}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers < 1:
            raise ValueError("n_layers must be positive")
        if not 0.0 <= self.drop_rate < 1.0:
            raise ValueError("drop_rate must be in [0, 1)")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        known = {item.name for item in fields(cls)}
        missing = [key for key in ("vocab_size", "context_length", "emb_dim", "n_heads", "n_layers") if key not in data]
        if missing:
            raise ValueError(f"model config is missing {', '.join(missing)}")
        return cls(**{key: data[key] for key in known if key in data})


# Published GPT-2 sizes (Radford et al., 2019). Head dimension is 64 in each.
_GPT2_SPECS: dict[str, tuple[int, int, int]] = {
    "124M": (768, 12, 12),
    "355M": (1024, 16, 24),
    "774M": (1280, 20, 36),
    "1558M": (1600, 25, 48),
}


def gpt2_config(size: str = "124M", **overrides) -> ModelConfig:
    """Return the architecture that matches a published GPT-2 checkpoint."""
    if size not in _GPT2_SPECS:
        known = ", ".join(_GPT2_SPECS)
        raise ValueError(f"Unknown GPT-2 size {size!r}. Expected one of: {known}.")
    emb_dim, n_heads, n_layers = _GPT2_SPECS[size]
    config = ModelConfig(
        vocab_size=50_257,
        context_length=1024,
        emb_dim=emb_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        drop_rate=0.1,
        qkv_bias=True,
    )
    if overrides:
        config = replace(config, **overrides)
    return config


def tiny_config(**overrides) -> ModelConfig:
    """A CPU-friendly model that still uses the GPT-2 vocabulary."""
    config = ModelConfig(
        vocab_size=50_257,
        context_length=32,
        emb_dim=32,
        n_heads=4,
        n_layers=2,
        drop_rate=0.0,
        qkv_bias=False,
    )
    if overrides:
        config = replace(config, **overrides)
    return config
