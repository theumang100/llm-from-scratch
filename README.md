# llm-from-scratch

A GPT-style language model implemented in PyTorch. The code trains on a CPU, loads the published GPT-2 124M weights, and fine-tunes for classification and instruction following.

This repository is an original implementation written as a study companion to Sebastian Raschka, *Build a Large Language Model (From Scratch)* (Manning, 2025). The book is the guide for the architecture and the order of the stages. The source, comments, and this document were written for this repository. The book is not included, and its text is not copied here.

## Architecture

Token ids become the sum of a learned token embedding and a learned position embedding. That vector passes through a stack of pre-norm transformer blocks. Each block is layer norm, causal multi-head attention, dropout, a residual add, then layer norm, a GELU feed-forward, dropout, and another residual add. A final layer norm and a linear vocabulary projection produce next-token logits.

```mermaid
flowchart TB
  ids[Token ids] --> emb[Token embedding plus learned position embedding]
  emb --> drop[Dropout]
  drop --> blocks[N transformer blocks]
  blocks --> lnf[Final layer norm]
  lnf --> head[Linear vocabulary projection]
  head --> logits[Next-token logits]

  subgraph oneBlock [One pre-norm block]
    direction TB
    h0[input] --> ln1[LayerNorm]
    ln1 --> mha[Causal multi-head attention]
    mha --> d1[Dropout]
    d1 --> add1[Residual add]
    add1 --> ln2[LayerNorm]
    ln2 --> ffn["Feed-forward: Linear, tanh-GELU, Linear"]
    ffn --> d2[Dropout]
    d2 --> add2[Residual add]
  end
```

Two details matter when the published GPT-2 weights are loaded. The GELU is the tanh approximation the checkpoint was trained with, not the erf form. The query, key, and value projections have biases (`qkv_bias=True`). A model trained from scratch in this repository leaves those biases off.

GPT-2 sizes implemented in `gpt2_config`:

| Name | Embedding | Heads | Layers | Context |
| --- | --- | --- | --- | --- |
| 124M | 768 | 12 | 12 | 1024 |
| 355M | 1024 | 16 | 24 | 1024 |
| 774M | 1280 | 20 | 36 | 1024 |
| 1558M | 1600 | 25 | 48 | 1024 |

Loading the 124M checkpoint ties the token embedding and the output projection, which is why the parameter count is 124,439,808.

## How the stages map to the book

| Book | Code |
| --- | --- |
| Chapter 2. Text data: BPE, sliding windows, token and position embeddings | `tokenizer.py`, `data.py`, `embeddings.py` |
| Chapter 3. Self-attention, causal masking, dropout, multi-head attention | `attention.py` |
| Chapter 4. Layer norm, GELU, feed-forward, residuals, the GPT stack, greedy generation | `model.py`, `generation.py` |
| Chapter 5. Loss and perplexity, the train/validation loop, temperature and top-k, checkpoints, OpenAI GPT-2 weights | `train.py`, `generation.py`, `gpt2_weights.py` |
| Chapter 6. Classification fine-tuning on the SMS Spam Collection | `classification.py` |
| Chapter 7. Alpaca-style instruction fine-tuning and evaluation | `instruction.py` |
| LoRA appendix | `lora.py` |

The table of contents in the reference edition used while writing this ends at Appendix A. Low-rank adaptation is included as the parameter-efficient method from the book's LoRA appendix: frozen weights plus a trainable update `B A` on the attention query and value projections, scaled by `alpha / rank`.

## Layout

```
src/llm_from_scratch/    installable package, one module per stage
scripts/                 pretrain, generate, load_gpt2, finetune_classifier, finetune_instruct
data/sample_instructions.json
tests/                   shape, mask, generation, training, weight-mapping, LoRA
.github/workflows/ci.yml CPU pytest on Ubuntu
```

Console scripts installed with the package: `llm-pretrain`, `llm-generate`, `llm-load-gpt2`, `llm-finetune-classifier`, `llm-finetune-instruct`.

Corpora, GPT-2 weights, and checkpoints are downloaded or written at runtime under `data/cache/` and `checkpoints/`. Both are gitignored. Nothing in the repository is an API key.

## Install

Python 3.10 or newer. Install a PyTorch build for the machine first (the CPU index is the right default on a machine without a GPU), then this package:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

`pick_device` uses CUDA when it is available, then Apple MPS, then CPU. Pass `--device cpu` to force the CPU. Tests and the smoke configs below are meant to run on CPU.

## Quickstart

Pretrain the tiny configuration (vocabulary 50,257, context 32, embedding 32, 2 layers, about 3.2M parameters) on a public-domain short story, then sample from the checkpoint:

```bash
python scripts/pretrain.py
```

The script downloads Charlotte Perkins Gilman's *The Yellow Wallpaper* (1892), Project Gutenberg ebook 1952, and keeps the first 20,000 characters. If every mirror fails, it uses a short excerpt bundled in the package. One run on CPU produced:

```text
device: cpu
corpus: data/cache/yellow_wallpaper.txt (20000 characters)
parameters: 3,242,752  train tokens: 4,842  val tokens: 539  stride: 16
step    0  train 10.813  val 10.824  ppl 49638.61
step   10  train 10.503  val 10.515  ppl 36431.66
step   20  train 10.044  val 10.090  ppl 23028.39
step   30  train 9.446  val 9.615  ppl 12657.11
step   40  train 9.085  val 9.122  ppl 8820.96
checkpoint: checkpoints/tiny-pretrain.pt
greedy:
It is very seldom
<followed by 24 newline characters>
sample (temperature=0.8, top_k=40):
It is very seldom can her said. is, for little John to and was can it.
 room room
 you said a, can
```

Initial loss is near `ln(50257) ≈ 10.82`, which is the loss of a uniform guess over the GPT-2 vocabulary. Forty steps lower the training loss from 10.813 to 9.085. That is learning, not fluency. Greedy decoding emitted newlines, the most common character in the training text. The temperature sample starts to reuse words from the story ("John", "little", "room") and is still not English.

Generate again from the checkpoint:

```bash
python scripts/generate.py --checkpoint checkpoints/tiny-pretrain.pt \
  --prompt "It is very seldom" --greedy --max-new-tokens 24
```

## Published GPT-2 weights

`scripts/load_gpt2.py` downloads the safetensors release of OpenAI's GPT-2 checkpoint from the Hugging Face `openai-community/gpt2` repository (about 548 MB for 124M) and copies it into this model. Attention and MLP kernels are stored as Conv1D weights of shape `(in_features, out_features)` and are transposed into `nn.Linear` weights. The fused QKV matrix is split into query, key, and value, in that order.

```bash
python scripts/load_gpt2.py
```

CPU run after the download, greedy, 30 new tokens, prompt `Every effort moves you`:

```text
device: cpu
loaded GPT-2 124M  parameters: 124,439,808
Every effort moves you forward.

The first step is to understand the importance of your work.

The second step is to understand the importance of your work.
```

The parameter count matches the published tied-weight total, and the first sentence is the continuation this prompt is known for. Greedy decoding then repeats a sentence. That is the decoder, not a loading error.

The same weights with temperature 0.8, top-k 40, 40 new tokens, and seed 0:

```bash
python scripts/generate.py --gpt2 124M --prompt "Every effort moves you" \
  --temperature 0.8 --top-k 40 --max-new-tokens 40 --seed 0
```

```text
Every effort moves you to the edge of an abyss, where you are no longer safe and no longer allowed to move or speak. The last thing you want to do is to die.

This is a powerful lesson
```

Larger GPT-2 sizes are selected with `--size` / `--gpt2` values `355M`, `774M`, and `1558M`. They were not downloaded in this run.

## Classification

`scripts/finetune_classifier.py` downloads the UCI SMS Spam Collection (5,574 messages, labels ham and spam), pads each message on the right, and trains a linear head on the last token. With a causal mask, the last position can attend to the whole window.

A CPU smoke test on a random tiny model, not on GPT-2, using the first 240 messages:

```bash
python scripts/finetune_classifier.py --subset 240 --max-steps 30 \
  --max-length 32 --context-length 32 --batch-size 8 \
  --checkpoint checkpoints/sms-smoke.pt \
  --text "Win a free prize now, click this link"
```

```text
sms rows: 5574
using subset: 240
split: train 194  val 23  test 23  majority baseline (train) 0.845
trainable parameters: 3,242,818
step    0  train 0.639  val 0.614  ppl 1.89  val_acc 0.870
step   10  train 0.407  val 0.355  ppl 1.50  val_acc 0.870
step   20  train 0.240  val 0.294  ppl 1.27  val_acc 0.870
step   24  train 0.162  val 0.279  ppl 1.18  val_acc 0.870
test_acc 0.870
prediction: ham (0.870)
```

One epoch is 24 optimizer steps at batch size 8 with the last incomplete batch dropped, so the run stops before `--max-steps 30`. Training loss falls. Validation accuracy stays at 0.870, which is the accuracy of predicting the majority class on that small split, and the spam-like probe is still classified as ham. This checks the training path. It is not a trained spam filter. A useful classifier needs the pretrained GPT-2 backbone (pass `--gpt2 124M`) and a full pass over the dataset.

## Instruction fine-tuning

`data/sample_instructions.json` is a small original Alpaca-style file (instruction, optional input, output). The loss is applied to the response tokens and the first end-of-text token. Prompt tokens and extra padding are ignored (`ignore_index=-100`). GPT-2 uses the same id for end-of-text and padding, so the collate keeps the first of those ids and ignores the rest.

```bash
python scripts/finetune_instruct.py --max-steps 30 --epochs 2 --batch-size 2 \
  --checkpoint checkpoints/instruct-smoke.pt
```

```text
instructions: train 13  val 3
trainable parameters: 3,243,776
step    0  train 10.857  val 10.788  ppl 51887.40
step   10  train 10.244  val 10.493  ppl 28114.96
step   14  train 10.060  val 10.418  ppl 23388.91
val lexical_f1 0.000  exact_match 0.000  n 3
```

The three validation completions were whitespace, so the lexical F1 and exact-match rates are 0. The loss moved. The model did not learn the responses in 14 steps from a random initialization.

Evaluation is a lexical overlap F1 between the generated completion and the reference answer, plus exact match after lowercasing. It runs without an external judge. It does not measure whether an answer is helpful, only whether the words overlap.

Chat with a checkpoint (instruction template on every line, `quit` to stop):

```bash
python scripts/generate.py --checkpoint checkpoints/instruct-smoke.pt --chat
```

Add `--instruct` to wrap a single `--prompt` in the same template. Omit both flags to continue raw text, which is what a base GPT-2 checkpoint expects.

LoRA on the same file, rank 4, ten requested steps (one epoch is 7 steps):

```bash
python scripts/finetune_instruct.py --lora --lora-rank 4 --max-steps 10 \
  --epochs 1 --checkpoint checkpoints/instruct-lora-smoke.pt
```

```text
lora adapters: 4
trainable parameters: 1,024
step    0  train 10.812  val 10.788  ppl 49595.99
step    7  train 10.853  val 10.784  ppl 51708.57
val lexical_f1 0.000  exact_match 0.000  n 3
```

Four adapters is two layers times the query and value projections. The base weights stay frozen, which is why only 1,024 parameters train. Loss did not improve, and the completions are unrelated to the references. That is the expected result of a few steps of LoRA on a randomly initialized model.

## Tests

```bash
python -m pytest
```

48 tests, all passing on CPU in about 1.4 seconds in this environment. They cover attention shapes and the causal mask (future positions get zero weight, and changing a future token does not change earlier outputs), GELU and layer norm, parameter counts, the sliding-window shift, greedy and top-k decoding, a training loop that reduces loss, checkpoint round-trip, the GPT-2 weight mapping against a fake state dict (transpose, QKV split, tied embeddings, rejected shapes), the SMS parser, instruction-target masking, and LoRA merge equality.

GitHub Actions (`.github/workflows/ci.yml`) installs the CPU PyTorch wheel and runs the same suite on Ubuntu.

## Limitations

- The tiny pretraining run is a smoke test. It is not a language model you would read.
- GPT-2 124M was loaded and sampled. It was not fine-tuned here. A 124M step is much slower on CPU than the tiny model.
- The SMS and instruction smoke tests show that the loops run. They do not show a quality gain over a majority-class or empty baseline.
- Weights are the Hugging Face safetensors conversion of OpenAI's published GPT-2 checkpoint, not a TensorFlow graph loaded directly. The tensor layout is the one that conversion preserves.
- The instruction metric is lexical overlap, not a human or model preference score.
- Training text, the SMS zip, and model weights are fetched when you run the scripts. The sandbox or CI job needs network access for those downloads. Unit tests do not download them. The GPT-2 BPE ranks come from `tiktoken` and are fetched once if they are not already cached.

## Credit and data

- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning Publications, 2025. Guide for the architecture and the training stages. Not the source of the code in this repository.
- OpenAI, GPT-2 (2019). Weights used through `openai-community/gpt2` on Hugging Face.
- Charlotte Perkins Gilman, *The Yellow Wallpaper* (1892), public domain, Project Gutenberg ebook 1952. Pretraining corpus.
- Tiago A. Almeida and José María Gómez Hidalgo, SMS Spam Collection, UCI Machine Learning Repository.
- Edward J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021). The adapter used by the LoRA module.
