import pytest
import torch

from llm_from_scratch.config import ModelConfig
from llm_from_scratch.model import GPTModel


@pytest.fixture
def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=100,
        context_length=16,
        emb_dim=32,
        n_heads=4,
        n_layers=2,
        drop_rate=0.0,
        qkv_bias=False,
    )


@pytest.fixture
def tiny_model(tiny_config) -> GPTModel:
    torch.manual_seed(0)
    return GPTModel(tiny_config)
