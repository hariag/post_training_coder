#!/usr/bin/env python3
"""Validate key GGUF metadata for the Qwen3.6-27B GGUF pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_kv_int(s: str) -> tuple[str, int]:
    if "=" not in s:
        raise argparse.ArgumentTypeError("Expected KEY=INT")
    k, v = s.split("=", 1)
    return k, int(v)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True)
    p.add_argument("--expect-key", action="append", default=[])
    p.add_argument("--expect-int", action="append", type=parse_kv_int, default=[])
    p.add_argument("--print-keys", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gguf_path = Path(args.gguf)
    if not gguf_path.exists():
        raise FileNotFoundError(gguf_path)

    print(f"GGUF: {gguf_path}")
    print(f"Size: {gguf_path.stat().st_size / (1024**3):.2f} GiB")

    try:
        from gguf import GGUFReader
    except Exception as exc:
        raise RuntimeError(
            "Python package 'gguf' is required for metadata validation. "
            "Install it in the conversion environment, e.g. `pip install gguf`."
        ) from exc

    reader = GGUFReader(str(gguf_path))
    fields = reader.fields

    if args.print_keys:
        for key in sorted(fields.keys()):
            print(key)

    for key in args.expect_key:
        if key not in fields:
            raise AssertionError(f"Missing expected key: {key}")
        print(f"OK key exists: {key}")

    for key, expected in args.expect_int:
        if key not in fields:
            raise AssertionError(f"Missing expected int key: {key}")
        value = fields[key].parts[-1]
        # gguf may expose numpy scalars/arrays depending on version.
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, list):
            value = value[0]
        actual = int(value)
        if actual != expected:
            raise AssertionError(f"{key}={actual}, expected {expected}")
        print(f"OK int: {key}={actual}")

    # Minimal tokenizer sanity checks. These keys can vary slightly by model,
    # so warn instead of failing.
    for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.chat_template"]:
        if key in fields:
            print(f"OK tokenizer metadata: {key}")
        else:
            print(f"WARN missing/variant tokenizer metadata: {key}")

    print("GGUF metadata validation completed.")


if __name__ == "__main__":
    main()
