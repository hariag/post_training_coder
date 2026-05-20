#!/usr/bin/env python3
"""Emit a compact stage status report for the Qwen3.6 skill pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def gb(path: Path) -> float:
    return path.stat().st_size / (1024 ** 3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lora-dir", required=True)
    p.add_argument("--merged-dir", required=True)
    p.add_argument("--gguf-dir", required=True)
    p.add_argument("--model-prefix", default="qwen3.6-27b-post")
    args = p.parse_args()

    lora_dir = Path(args.lora_dir)
    merged_dir = Path(args.merged_dir)
    gguf_dir = Path(args.gguf_dir)

    fp16 = gguf_dir / f"{args.model_prefix}-F16.gguf"
    q4 = gguf_dir / f"{args.model_prefix}-Q4_K_M.gguf"
    summary = lora_dir / "train_summary.json"

    print("# Pipeline Status")

    if summary.exists():
        data = json.loads(summary.read_text(encoding="utf-8"))
        print(f"- train_profile: {data.get('profile')}")
        print(f"- samples: {data.get('filtered_samples')}/{data.get('raw_samples')}")
        print(f"- runtime_sec: {data.get('train_runtime_sec')}")
        print(f"- load_in_4bit: {data.get('load_in_4bit')}")
    else:
        print("- train_summary: missing")

    merged_ok = (merged_dir / "config.json").exists()
    print(f"- merged_ready: {merged_ok}")

    if fp16.exists():
        print(f"- fp16_gguf_gib: {gb(fp16):.2f}")
    else:
        print("- fp16_gguf: missing")

    if q4.exists():
        print(f"- q4_gguf_gib: {gb(q4):.2f}")
    else:
        print("- q4_gguf: missing")


if __name__ == "__main__":
    main()
