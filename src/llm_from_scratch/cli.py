"""Command-line entry points for pretraining, generation, and fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from llm_from_scratch.classification import (
    GPTForClassification,
    classification_accuracy,
    classification_loss,
    download_sms_spam,
    majority_baseline,
    make_classification_loader,
    predict_label,
    stratified_split,
)
from llm_from_scratch.config import ModelConfig, tiny_config
from llm_from_scratch.corpus import load_public_domain_text
from llm_from_scratch.data import make_pretrain_loaders
from llm_from_scratch.device import pick_device, set_seed
from llm_from_scratch.generation import generate_text
from llm_from_scratch.gpt2_weights import load_pretrained_gpt2
from llm_from_scratch.instruction import (
    evaluate_instructions,
    format_prompt,
    load_instruction_file,
    make_instruction_loader,
    split_examples,
)
from llm_from_scratch.lora import apply_lora
from llm_from_scratch.model import GPTModel, count_parameters
from llm_from_scratch.tokenizer import GPT2Tokenizer
from llm_from_scratch.train import adamw, load_checkpoint, run_training, save_checkpoint, sequence_loss


def _print_device(device: torch.device) -> None:
    print(f"device: {device}")


def _build_gpt_from_checkpoint(path: Path, device: torch.device) -> GPTModel:
    payload = load_checkpoint(path, map_location=device)
    if "config" not in payload:
        raise ValueError(f"checkpoint {path} has no model config")
    model = GPTModel(ModelConfig.from_dict(payload["config"]))
    extra = payload.get("extra") or {}
    lora = extra.get("lora")
    if lora:
        apply_lora(
            model,
            rank=int(lora["rank"]),
            alpha=float(lora["alpha"]),
            target_names=tuple(lora.get("targets", ("W_query", "W_value"))),
        )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def pretrain_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pretrain a small GPT on public-domain text.")
    parser.add_argument("--text", type=str, default=None, help="Local UTF-8 text file. Defaults to a Gutenberg download.")
    parser.add_argument("--cache-dir", type=str, default="data/cache")
    parser.add_argument("--max-chars", type=int, default=20_000)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/tiny-pretrain.pt")
    parser.add_argument("--prompt", type=str, default="It is very seldom")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = pick_device(args.device)
    _print_device(device)
    if args.text:
        text = Path(args.text).read_text(encoding="utf-8")
        source = args.text
        if args.max_chars:
            text = text[: args.max_chars]
    else:
        text, source = load_public_domain_text(args.cache_dir, max_chars=args.max_chars)
    print(f"corpus: {source} ({len(text)} characters)")

    tokenizer = GPT2Tokenizer()
    stride = args.stride if args.stride is not None else max(1, args.context_length // 2)
    config = tiny_config(
        context_length=args.context_length,
        emb_dim=args.emb_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    )
    train_loader, val_loader, n_train, n_val = make_pretrain_loaders(
        text,
        tokenizer,
        context_length=config.context_length,
        stride=stride,
        batch_size=args.batch_size,
    )
    model = GPTModel(config).to(device)
    print(
        f"parameters: {count_parameters(model):,}  "
        f"train tokens: {n_train:,}  val tokens: {n_val:,}  stride: {stride}"
    )
    optimizer = adamw(model, lr=args.lr, weight_decay=args.weight_decay)
    history = run_training(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        loss_fn=sequence_loss,
        epochs=args.epochs,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
    )
    save_checkpoint(
        args.checkpoint,
        model,
        optimizer=optimizer,
        extra={"history": history, "prompt": args.prompt},
    )
    print(f"checkpoint: {args.checkpoint}")
    greedy = generate_text(
        model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens, temperature=0.0, top_k=None, device=device
    )
    sampled = generate_text(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )
    print("greedy:")
    print(greedy.text)
    print(f"sample (temperature={args.temperature}, top_k={args.top_k}):")
    print(sampled.text)
    return 0


def generate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate text from a checkpoint or from published GPT-2 weights.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=str, default=None)
    source.add_argument("--gpt2", type=str, default=None, choices=["124M", "355M", "774M", "1558M"])
    parser.add_argument("--prompt", type=str, default=None, help="Raw prompt. Required unless --chat is set.")
    parser.add_argument("--instruct", action="store_true", help="Wrap --prompt in the Alpaca-style instruction template.")
    parser.add_argument("--chat", action="store_true", help="Read instructions from stdin until EOF or 'quit'.")
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true", help="Argmax decoding. Ignores temperature and top-k.")
    parser.add_argument("--seed", type=int, default=None, help="Seed used before sampling. Greedy decoding does not need it.")
    parser.add_argument("--cache-dir", type=str, default="data/cache/gpt2")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    if not args.chat and not args.prompt:
        parser.error("--prompt is required unless --chat is set")
    if args.seed is not None:
        set_seed(args.seed)

    device = pick_device(args.device)
    _print_device(device)
    tokenizer = GPT2Tokenizer()
    if args.gpt2:
        print(f"loading published GPT-2 {args.gpt2} weights")
        model = load_pretrained_gpt2(args.gpt2, cache_dir=args.cache_dir).to(device)
    else:
        model = _build_gpt_from_checkpoint(Path(args.checkpoint), device)
    print(f"parameters: {count_parameters(model):,}")
    model.eval()

    temperature = 0.0 if args.greedy else args.temperature
    top_k = None if args.greedy else args.top_k

    def _one(prompt: str) -> str:
        text = format_prompt({"instruction": prompt, "input": ""}) if args.instruct or args.chat else prompt
        result = generate_text(
            model,
            tokenizer,
            text,
            max_new_tokens=args.max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )
        return result.completion if (args.instruct or args.chat) else result.text

    if args.chat:
        print("Enter an instruction. Submit 'quit' or an empty line to stop.")
        while True:
            try:
                message = input("you> ")
            except EOFError:
                print()
                break
            if message.strip().lower() in {"quit", "exit", ""}:
                break
            print("model>", _one(message))
        return 0

    print(_one(args.prompt))
    return 0


def load_gpt2_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download published GPT-2 weights and generate a short sample.")
    parser.add_argument("--size", type=str, default="124M", choices=["124M", "355M", "774M", "1558M"])
    parser.add_argument("--prompt", type=str, default="Every effort moves you")
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--cache-dir", type=str, default="data/cache/gpt2")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    _print_device(device)
    model = load_pretrained_gpt2(args.size, cache_dir=args.cache_dir).to(device)
    model.eval()
    tokenizer = GPT2Tokenizer()
    print(f"loaded GPT-2 {args.size}  parameters: {count_parameters(model):,}")
    result = generate_text(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )
    print(result.text)
    return 0


def finetune_classifier_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune a GPT classifier on the UCI SMS Spam Collection.")
    parser.add_argument("--cache-dir", type=str, default="data/cache")
    parser.add_argument("--gpt2", type=str, default=None, choices=["124M", "355M", "774M", "1558M"])
    parser.add_argument("--context-length", type=int, default=48)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--subset", type=int, default=0, help="If positive, train on this many examples.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/sms-classifier.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--text", type=str, default=None, help="Optional message to classify after training.")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = pick_device(args.device)
    _print_device(device)
    rows = download_sms_spam(args.cache_dir)
    print(f"sms rows: {len(rows)}")
    if args.subset and args.subset > 0:
        rows = rows[: args.subset]
        print(f"using subset: {len(rows)}")
    train_rows, val_rows, test_rows = stratified_split(rows, val_ratio=0.1, test_ratio=0.1, seed=args.seed)
    print(
        f"split: train {len(train_rows)}  val {len(val_rows)}  test {len(test_rows)}  "
        f"majority baseline (train) {majority_baseline(train_rows):.3f}"
    )
    tokenizer = GPT2Tokenizer()
    if args.gpt2:
        gpt = load_pretrained_gpt2(args.gpt2, cache_dir=Path(args.cache_dir) / "gpt2")
        max_length = min(args.max_length, gpt.config.context_length)
    else:
        gpt = GPTModel(
            tiny_config(
                context_length=args.context_length,
                emb_dim=args.emb_dim,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
            )
        )
        max_length = args.max_length
    model = GPTForClassification(gpt, num_classes=2).to(device)
    if args.freeze_backbone:
        for param in model.gpt.parameters():
            param.requires_grad_(False)
    print(f"trainable parameters: {count_parameters(model, trainable_only=True):,}")
    train_loader = make_classification_loader(train_rows, tokenizer, max_length, args.batch_size, shuffle=True)
    val_loader = make_classification_loader(val_rows, tokenizer, max_length, args.batch_size, shuffle=False) if val_rows else None
    test_loader = make_classification_loader(test_rows, tokenizer, max_length, args.batch_size, shuffle=False) if test_rows else None
    optimizer = adamw(model, lr=args.lr, weight_decay=0.01)
    history = run_training(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        loss_fn=classification_loss,
        epochs=args.epochs,
        max_steps=args.max_steps,
        eval_every=10,
        eval_batches=4,
        metric_fn=classification_accuracy,
    )
    test_acc = classification_accuracy(model, test_loader, device) if test_loader is not None else float("nan")
    print(f"test_acc {test_acc:.3f}")
    save_checkpoint(
        args.checkpoint,
        model,
        optimizer=optimizer,
        extra={"history": history, "test_accuracy": test_acc, "labels": ["ham", "spam"]},
    )
    print(f"checkpoint: {args.checkpoint}")
    if args.text:
        label, probability = predict_label(model, tokenizer, args.text, max_length, device)
        print(f"prediction: {label} ({probability:.3f})")
    return 0


def finetune_instruct_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Instruction-tune a GPT on an Alpaca-style JSON file.")
    parser.add_argument("--data", type=str, default="data/sample_instructions.json")
    parser.add_argument("--gpt2", type=str, default=None, choices=["124M", "355M", "774M", "1558M"])
    parser.add_argument("--cache-dir", type=str, default="data/cache/gpt2")
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora", action="store_true", help="Train low-rank adapters on query and value projections.")
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/instruct.pt")
    parser.add_argument("--responses", type=str, default=None, help="Optional JSON file for generated validation responses.")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = pick_device(args.device)
    _print_device(device)
    examples = load_instruction_file(args.data)
    train_examples, val_examples = split_examples(examples, args.val_ratio, args.seed)
    print(f"instructions: train {len(train_examples)}  val {len(val_examples)}")
    tokenizer = GPT2Tokenizer()
    if args.gpt2:
        model = load_pretrained_gpt2(args.gpt2, cache_dir=args.cache_dir)
    else:
        model = GPTModel(
            tiny_config(
                context_length=args.context_length,
                emb_dim=args.emb_dim,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
            )
        )
    lora_meta = None
    if args.lora:
        replaced = apply_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)
        lora_meta = {"rank": args.lora_rank, "alpha": args.lora_alpha, "targets": ["W_query", "W_value"]}
        print(f"lora adapters: {len(replaced)}")
    model.to(device)
    print(f"trainable parameters: {count_parameters(model, trainable_only=True):,}")
    max_length = min(args.max_length, model.config.context_length)
    train_loader = make_instruction_loader(train_examples, tokenizer, args.batch_size, shuffle=True, max_length=max_length)
    val_loader = (
        make_instruction_loader(val_examples, tokenizer, args.batch_size, shuffle=False, max_length=max_length)
        if val_examples
        else None
    )
    optimizer = adamw(model, lr=args.lr, weight_decay=0.01)
    history = run_training(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        loss_fn=sequence_loss,
        epochs=args.epochs,
        max_steps=args.max_steps,
        eval_every=10,
        eval_batches=4,
    )
    report = {"n": 0}
    if val_examples:
        report = evaluate_instructions(
            model,
            tokenizer,
            val_examples,
            max_new_tokens=16,
            temperature=0.0,
            device=device,
        )
        print(
            f"val lexical_f1 {report['lexical_f1']:.3f}  exact_match {report['exact_match']:.3f}  n {report['n']}"
        )
        for row in report["rows"][:3]:
            print(f"  instruction: {row['instruction']}")
            print(f"  reference:   {row['reference']}")
            print(f"  completion:  {row['completion']}")
    save_checkpoint(
        args.checkpoint,
        model,
        optimizer=optimizer,
        extra={"history": history, "lora": lora_meta, "eval": {k: v for k, v in report.items() if k != "rows"}},
    )
    print(f"checkpoint: {args.checkpoint}")
    if args.responses and report.get("rows"):
        path = Path(args.responses)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report["rows"], indent=2), encoding="utf-8")
        print(f"responses: {path}")
    return 0
