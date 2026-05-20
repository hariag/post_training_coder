#!/usr/bin/env python3
"""Train a Qwen3.6-27B LoRA adapter with Unsloth SFT.

Expected JSONL rows:
  {"messages": [{"role": "user", "content": "..."}, ...]}
or:
  {"text": "..."}
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# Unsloth must be imported before TRL/Transformers-heavy training imports.
from unsloth import FastLanguageModel  # noqa: E402

from datasets import load_dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--profile", choices=["accuracy", "balanced", "speed"], default="balanced")
    p.add_argument("--max-seq-length", type=int, default=32768)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--save-steps", type=int, default=0)
    p.add_argument("--logging-steps", type=int, default=1)
    p.add_argument("--num-proc", type=int, default=1, help="Dataset map/filter process count")
    p.add_argument("--min-quality-score", type=float, default=3.0)
    p.add_argument("--packing", action="store_true", help="Enable sequence packing for faster throughput")
    p.add_argument(
        "--target-modules",
        choices=["all-linear", "qkv-mlp"],
        default="qkv-mlp",
        help="LoRA target modules. qkv-mlp follows the 180-server script.",
    )
    p.add_argument("--load-in-4bit", action="store_true", help="Force 4bit loading")
    p.add_argument("--no-load-in-4bit", action="store_true", help="Force non-4bit loading")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    train_jsonl = Path(args.train_jsonl)
    if not train_jsonl.exists():
        raise FileNotFoundError(f"Training JSONL not found: {train_jsonl}")

    if args.load_in_4bit and args.no_load_in_4bit:
        raise ValueError("Cannot set both --load-in-4bit and --no-load-in-4bit.")

    if args.load_in_4bit:
        load_in_4bit = True
    elif args.no_load_in_4bit:
        load_in_4bit = False
    else:
        # Balanced/speed profiles default to 4bit for faster iteration,
        # accuracy profile defaults to non-quantized base loading.
        load_in_4bit = args.profile in ("balanced", "speed")

    target_modules = (
        "all-linear"
        if args.target_modules == "all-linear"
        else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    if args.profile == "speed" and args.max_seq_length == 32768:
        args.max_seq_length = 8192
    if args.profile == "accuracy" and args.max_seq_length < 8192:
        args.max_seq_length = 8192

    print(
        f"[stage] load_model profile={args.profile} load_in_4bit={load_in_4bit} "
        f"max_seq_length={args.max_seq_length}",
        flush=True,
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=load_in_4bit,
        dtype=None,
        trust_remote_code=True,
        use_exact_model_name=True,
        local_files_only=args.offline or Path(args.base_model).exists(),
    )

    print(f"[stage] apply_lora target_modules={args.target_modules}", flush=True)
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    print(f"[stage] load_dataset {train_jsonl}", flush=True)
    dataset = load_dataset("json", data_files={"train": str(train_jsonl)}, split="train")
    raw_count = len(dataset)

    def to_text(example: dict) -> dict:
        if "text" in example and example["text"]:
            return {"text": example["text"]}
        if "messages" not in example:
            raise ValueError("Each row must contain either 'text' or 'messages'.")
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    if args.min_quality_score > 0:
        dataset = dataset.filter(
            lambda ex: ex.get("quality", {}).get("avg_score", args.min_quality_score) >= args.min_quality_score,
            num_proc=args.num_proc,
        )
    filtered_count = len(dataset)
    if filtered_count == 0:
        raise RuntimeError("No rows left after quality filtering; lower --min-quality-score.")

    dataset = dataset.map(
        to_text,
        remove_columns=[c for c in dataset.column_names if c != "text"],
        num_proc=args.num_proc,
    )

    save_strategy = "steps" if args.save_steps > 0 else "no"

    print(
        f"[stage] train samples={filtered_count}/{raw_count} "
        f"epochs={args.epochs} lr={args.learning_rate}",
        flush=True,
    )
    sft_args = dict(
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        bf16=True,
        optim="adamw_8bit",
        seed=args.seed,
        report_to="none",
        logging_steps=args.logging_steps,
        save_strategy=save_strategy,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        packing=args.packing,
        save_total_limit=2,
    )
    if args.save_steps > 0:
        sft_args["save_steps"] = args.save_steps

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        args=SFTConfig(**sft_args),
    )
    train_result = trainer.train()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    summary = {
        "profile": args.profile,
        "raw_samples": raw_count,
        "filtered_samples": filtered_count,
        "min_quality_score": args.min_quality_score,
        "load_in_4bit": load_in_4bit,
        "target_modules": args.target_modules,
        "max_seq_length": args.max_seq_length,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "global_step": int(getattr(train_result, "global_step", 0)),
        "train_runtime_sec": round(time.time() - t0, 2),
    }
    with open(Path(args.output_dir) / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"LoRA adapter saved to: {args.output_dir}")
    print(f"Training summary: {Path(args.output_dir) / 'train_summary.json'}")


if __name__ == "__main__":
    main()
