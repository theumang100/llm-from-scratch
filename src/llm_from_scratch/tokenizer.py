"""GPT-2 byte-pair encoding via tiktoken.

The encoding is the one published with GPT-2: a vocabulary of 50,257 tokens,
including the special end-of-text marker used as both a separator and a pad.
"""

from __future__ import annotations

import tiktoken


class GPT2Tokenizer:
    """Thin wrapper around tiktoken's `gpt2` encoding."""

    eos_token = "<|endoftext|>"

    def __init__(self) -> None:
        self._encoding = tiktoken.get_encoding("gpt2")
        self.eos_id = int(self._encoding.eot_token)
        self.vocab_size = self._encoding.n_vocab

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(text, allowed_special={self.eos_token})

    def decode(self, token_ids: list[int]) -> str:
        return self._encoding.decode(list(token_ids))
