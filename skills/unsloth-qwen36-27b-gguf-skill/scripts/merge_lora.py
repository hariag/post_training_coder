#!/usr/bin/env python3
"""Merge a LoRA adapter into the base Qwen3.6-27B HF checkpoint."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--lora-dir", required=True)
    p.add_argument("--merged-dir", required=True)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--device-map", default="cpu")
    p.add_argument("--max-shard-size", default="5GB")
    return p.parse_args()


def dtype_from_name(name: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def copy_if_exists(src_dir: Path, dst_dir: Path, filenames: list[str]) -> None:
    for name in filenames:
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, dst_dir / name)


def main() -> None:
    args = parse_args()

    base_dir = Path(args.base_model)
    lora_dir = Path(args.lora_dir)
    merged_dir = Path(args.merged_dir)
    if not lora_dir.exists():
        raise FileNotFoundError(f"LoRA dir not found: {lora_dir}")

    merged_dir.mkdir(parents=True, exist_ok=True)

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype_from_name(args.dtype),
        device_map=args.device_map,
        trust_remote_code=True,
        local_files_only=base_dir.exists(),
    )
    model = PeftModel.from_pretrained(base, str(lora_dir))
    model = model.merge_and_unload()

    model.save_pretrained(
        str(merged_dir),
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )

    tok = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=base_dir.exists(),
    )
    tok.save_pretrained(str(merged_dir))

    # Keep original tokenizer/config sidecar files when present.
    copy_if_exists(
        base_dir,
        merged_dir,
        [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "merges.txt",
            "vocab.json",
        ],
    )

    print(f"Merged model saved to: {merged_dir}")


if __name__ == "__main__":
    main()
