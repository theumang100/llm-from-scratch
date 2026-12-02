"""A GPT-style language model implemented for study.

The architecture and the training stages follow Sebastian Raschka,
*Build a Large Language Model (From Scratch)* (Manning, 2025). The code in
this package is an original implementation of those ideas.
"""

from llm_from_scratch.attention import CausalSelfAttention, MultiHeadAttention, SelfAttention
from llm_from_scratch.config import ModelConfig, gpt2_config, tiny_config
from llm_from_scratch.generation import generate, generate_text
from llm_from_scratch.model import GPTModel, count_parameters
from llm_from_scratch.tokenizer import GPT2Tokenizer

__version__ = "0.1.0"

__all__ = [
    "CausalSelfAttention",
    "GPT2Tokenizer",
    "GPTModel",
    "ModelConfig",
    "MultiHeadAttention",
    "SelfAttention",
    "__version__",
    "count_parameters",
    "generate",
    "generate_text",
    "gpt2_config",
    "tiny_config",
]
