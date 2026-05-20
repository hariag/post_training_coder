#!/usr/bin/env python3
"""Patch qwen35.block_count in a GGUF file when the converter writes the wrong layer count.

This is intentionally narrow. Use only for the known Qwen3.6/Qwen35-compatible
metadata issue where the GGUF has qwen35.block_count=65 but the model has 64
decoder layers.
"""

from __future__ import annotations

import argparse
import shutil
import struct
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True)
    p.add_argument("--key", default="qwen35.block_count")
    p.add_argument("--expected", type=int, default=64)
    p.add_argument("--backup", action="store_true", help="Create .bak before patching")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.gguf)
    if not path.exists():
        raise FileNotFoundError(path)

    key = args.key.encode("utf-8")

    if args.backup:
        backup = path.with_suffix(path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(path, backup)
            print(f"Backup written: {backup}")

    with path.open("r+b") as f:
        # Metadata keys are near the beginning for normal GGUFs; read more than
        # the minimal snippet to be safer.
        head = f.read(1_000_000)
        idx = head.find(key)
        if idx < 8:
            raise RuntimeError(f"Key not found or malformed: {args.key}")

        key_len = struct.unpack("<Q", head[idx - 8 : idx])[0]
        if key_len != len(key):
            raise RuntimeError(
                f"Found key bytes but preceding key length is {key_len}, expected {len(key)}. "
                "Refusing to patch."
            )

        value_type_pos = idx + key_len
        value_pos = value_type_pos + 4
        current = struct.unpack("<I", head[value_pos : value_pos + 4])[0]

        if current == args.expected:
            print(f"{args.key} already {args.expected}; no patch needed.")
            return

        print(f"Patching {args.key}: {current} -> {args.expected}")
        f.seek(value_pos)
        f.write(struct.pack("<I", args.expected))


if __name__ == "__main__":
    main()
