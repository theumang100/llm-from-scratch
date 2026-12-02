import torch

from llm_from_scratch.instruction import (
    EncodedInstruction,
    collate_instructions,
    encode_instruction,
    evaluate_instructions,
    format_prompt,
    lexical_f1,
    load_instruction_file,
)
from llm_from_scratch.tokenizer import GPT2Tokenizer


def test_collate_masks_prompt_and_extra_pads():
    batch = [
        EncodedInstruction(token_ids=[1, 2, 3, 0], prompt_len=2),
        EncodedInstruction(token_ids=[4, 5, 0], prompt_len=1),
    ]
    inputs, targets = collate_instructions(batch, pad_id=0)
    assert inputs.tolist() == [[1, 2, 3], [4, 5, 0]]
    assert targets.tolist() == [[-100, 3, 0], [5, 0, -100]]


def test_real_tokenizer_targets_are_the_response():
    tokenizer = GPT2Tokenizer()
    example = {"instruction": "Name the primary color of the sky.", "input": "", "output": "Blue."}
    encoded = encode_instruction(example, tokenizer)
    _inputs, targets = collate_instructions([encoded], pad_id=tokenizer.eos_id)
    kept = [token for token in targets[0].tolist() if token != -100]
    assert kept == tokenizer.encode("Blue.") + [tokenizer.eos_id]
    prompt = format_prompt(example)
    assert prompt.endswith("### Response:\n")
    assert "Name the primary color of the sky." in prompt


def test_lexical_f1_and_sample_file():
    assert lexical_f1("Paris", "Paris") == 1.0
    assert lexical_f1("the pacific ocean", "Pacific") > 0
    assert lexical_f1("nothing", "else") == 0.0
    rows = load_instruction_file("data/sample_instructions.json")
    assert len(rows) >= 8
    assert {"instruction", "input", "output"} <= set(rows[0])


def test_evaluate_instructions_runs_on_a_tiny_model():
    from llm_from_scratch.config import ModelConfig
    from llm_from_scratch.model import GPTModel

    torch.manual_seed(0)
    config = ModelConfig(vocab_size=50257, context_length=32, emb_dim=16, n_heads=2, n_layers=1, drop_rate=0.0)
    model = GPTModel(config)
    tokenizer = GPT2Tokenizer()
    report = evaluate_instructions(
        model,
        tokenizer,
        [{"instruction": "Say hello.", "input": "", "output": "hello"}],
        max_new_tokens=3,
        device=torch.device("cpu"),
    )
    assert report["n"] == 1
    assert 0.0 <= report["lexical_f1"] <= 1.0
    assert "completion" in report["rows"][0]
