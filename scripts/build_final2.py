#!/usr/bin/env python3
"""Custom GGUF builder for Qwen3.6-27B merged models.

Unlike the official convert_hf_to_gguf.py, this builder:
- Writes SSM architecture KV keys (ssm_conv_kernel, ssm_inner_size, etc.)
- Maps SSM tensors with correct naming (ssm_in, ssm_conv1d, ssm_dt_bias, ssm_a_log)
- Sets block_count=64 (not 65 from config)
- Adds tokenizer.ggml.model=gpt2 and tokenizer.ggml.pre=qwen
- Squeezes conv1d.weight dim0 for compat

USE THIS instead of the official converter for Qwen3.6 merged models.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from gguf import GGUFWriter

# ── SSM defaults for Qwen3.6-27B ──
SSM_DEFAULTS = {
    "ssm_conv_kernel": 4,
    "ssm_inner_size": 10240,
    "ssm_state_size": 48,
    "ssm_time_step_rank": 48,
    "ssm_dt_b_c_rms": True,
    "ssm_group_count": 1,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build Qwen3.6-27B GGUF with full SSM metadata"
    )
    p.add_argument("--merged-dir", required=True, help="Path to merged HF model directory")
    p.add_argument("--output", required=True, help="Output GGUF file path")
    p.add_argument("--arch", default="qwen3next")
    p.add_argument("--block-count", type=int, default=64, help="Override block_count (default 64)")
    p.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    p.add_argument("--skip-verify", action="store_true", help="Skip config.json/tokenizer validation")
    return p.parse_args()


def load_configs(merged_dir: Path) -> tuple[dict, dict]:
    """Load model config and tokenizer config, with fallbacks."""
    cfg_path = merged_dir / "config.json"
    tok_path = merged_dir / "tokenizer_config.json"

    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {merged_dir}")
    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer_config.json not found in {merged_dir}")

    with open(cfg_path) as f:
        config = json.load(f)
    with open(tok_path) as f:
        tokenizer_config = json.load(f)

    text_config = config.get("text_config", config)
    return text_config, tokenizer_config


def build_mapping(num_layers: int) -> dict[str, str]:
    """Build HF safetensors → GGUF tensor name mapping for all 64 layers."""
    P = "model.language_model"
    mapping: dict[str, str] = {}

    # Embedding / output
    mapping.update({
        f"{P}.embed_tokens.weight": "token_embd.weight",
        f"{P}.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    })

    # Per-layer: attention + FFN + SSM
    for i in range(num_layers):
        b = f"blk.{i}"
        L = f"{P}.layers.{i}"
        mapping.update({
            # Attention
            f"{L}.input_layernorm.weight": f"{b}.attn_norm.weight",
            f"{L}.post_attention_layernorm.weight": f"{b}.post_attention_norm.weight",
            f"{L}.self_attn.q_proj.weight": f"{b}.attn_q.weight",
            f"{L}.self_attn.k_proj.weight": f"{b}.attn_k.weight",
            f"{L}.self_attn.v_proj.weight": f"{b}.attn_v.weight",
            f"{L}.self_attn.o_proj.weight": f"{b}.attn_output.weight",
            f"{L}.self_attn.q_norm.weight": f"{b}.attn_q_norm.weight",
            f"{L}.self_attn.k_norm.weight": f"{b}.attn_k_norm.weight",
            # FFN
            f"{L}.mlp.gate_proj.weight": f"{b}.ffn_gate.weight",
            f"{L}.mlp.up_proj.weight": f"{b}.ffn_up.weight",
            f"{L}.mlp.down_proj.weight": f"{b}.ffn_down.weight",
            # SSM (linear_attn)
            f"{L}.linear_attn.norm.weight": f"{b}.ssm_norm.weight",
            f"{L}.linear_attn.in_proj_a.weight": f"{b}.ssm_in.weight",
            f"{L}.linear_attn.in_proj_b.weight": f"{b}.ssm_in_b.weight",
            f"{L}.linear_attn.in_proj_qkv.weight": f"{b}.ssm_qkv.weight",
            f"{L}.linear_attn.in_proj_z.weight": f"{b}.ssm_z.weight",
            f"{L}.linear_attn.out_proj.weight": f"{b}.ssm_out.weight",
            f"{L}.linear_attn.conv1d.weight": f"{b}.ssm_conv1d.weight",
            f"{L}.linear_attn.dt_bias": f"{b}.ssm_dt_bias.weight",
            f"{L}.linear_attn.A_log": f"{b}.ssm_a_log.weight",
        })

    return mapping


def write_metadata(gguf: GGUFWriter, tc: dict, tk: dict, config: dict, num_layers: int, merged_dir: Path) -> None:
    """Write all required GGUF metadata KV keys."""
    hs = tc["hidden_size"]
    ff = tc.get("intermediate_size", 17408)
    nh = tc["num_attention_heads"]
    nkv = tc.get("num_key_value_heads", nh)
    hd = tc.get("head_dim", hs // nh)
    ctx = tc.get("max_position_embeddings", 32768)
    rope_theta = tc.get("rope_theta") or 1_000_000.0
    eps = tc.get("rms_norm_eps", 1e-6)
    bos = tk.get("bos_token_id", tc.get("bos_token_id", 151643))
    eos = tk.get("eos_token_id", tc.get("eos_token_id", 151645))

    gguf.add_block_count(num_layers)
    gguf.add_context_length(ctx)
    gguf.add_embedding_length(hs)
    gguf.add_feed_forward_length(ff)
    gguf.add_head_count(nh)
    gguf.add_head_count_kv(nkv)
    gguf.add_rope_dimension_count(hd)
    gguf.add_rope_dimension_sections([64, 64, 64, 64])
    gguf.add_rope_freq_base(rope_theta)
    gguf.add_file_type(1)  # FP16
    gguf.add_name("Qwen3.6-27B-PostTrained")
    gguf.add_bos_token_id(bos)
    gguf.add_eos_token_id(eos)
    gguf.add_layer_norm_rms_eps(eps)

    # Full attention interval — REQUIRED for Ollama qwen3next inference
    full_attn_interval = tc.get("full_attention_interval", 1)
    gguf.add_uint32("qwen3next.attention.full_attention_interval", full_attn_interval)

    # SSM architecture keys — REQUIRED for Ollama qwen3next loader
    gguf.add_ssm_conv_kernel(SSM_DEFAULTS["ssm_conv_kernel"])
    gguf.add_ssm_inner_size(SSM_DEFAULTS["ssm_inner_size"])
    gguf.add_ssm_state_size(SSM_DEFAULTS["ssm_state_size"])
    gguf.add_ssm_time_step_rank(SSM_DEFAULTS["ssm_time_step_rank"])
    gguf.add_ssm_dt_b_c_rms(SSM_DEFAULTS["ssm_dt_b_c_rms"])
    gguf.add_ssm_group_count(SSM_DEFAULTS["ssm_group_count"])

    # Tokenizer metadata — REQUIRED or Ollama fails to load
    gguf.add_tokenizer_model("gpt2")
    gguf.add_tokenizer_pre("default")

    # Tokenizer vocabulary — REQUIRED for llama.cpp/Ollama to load
    import json as _json
    tok_path = merged_dir / "tokenizer.json"
    with open(tok_path) as f:
        tok_data = _json.load(f)
    vocab = tok_data.get("model", {}).get("vocab", {})
    merges = tok_data.get("model", {}).get("merges", [])
    # Convert vocab dict to sorted list of (token, token_id) tuples
    tokens = sorted(vocab.items(), key=lambda x: x[1])
    token_names = [t for t, _ in tokens]
    # Pad to actual model vocab_size (tokenizer.json may have fewer entries)
    actual_vocab = tc.get("vocab_size", len(token_names))
    while len(token_names) < actual_vocab:
        token_names.append(f"[PAD{len(token_names)}]")
    gguf.add_token_list(token_names)
    # add_token_merges expects space-joined strings, but tokenizer.json stores
    # merges as list of pairs [["token1", "token2"], ...] — join them first
    merges_formatted = [f"{a} {b}" for a, b in merges]
    gguf.add_token_merges(merges_formatted)
    # add_token_list auto-sets vocab_size = len(tokens_padded) = 248320 ✅


def write_tensors(gguf: GGUFWriter, merged_dir: Path, mapping: dict[str, str],
                  dtype: torch.dtype) -> int:
    """Write all mapped tensors from safetensors shards."""
    index_path = merged_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"model.safetensors.index.json not found in {merged_dir}")

    with open(index_path) as f:
        all_files = sorted(set(json.load(f)["weight_map"].values()))

    count = 0
    for fn in all_files:
        with safe_open(str(merged_dir / fn), framework="pt", device="cpu") as sf:
            for key in sf.keys():
                mapped = mapping.get(key)
                if mapped is None:
                    continue
                t = sf.get_tensor(key)
                # conv1d.weight can be 3D [K, 1, W]; GGUF expects 2D [K, W]
                # squeeze dim0 only works if dim0==1 (shape [1, K, W])
                # but Qwen3.6 stores it as [K, 1, W] — need to squeeze dim1
                if "conv1d" in key and len(t.shape) == 3:
                    if t.shape[0] == 1:
                        t = t.squeeze(0)
                    elif t.shape[1] == 1:
                        t = t.squeeze(1)
                    else:
                        t = t.squeeze(0)  # fallback
                gguf.add_tensor(mapped, t.to(dtype).numpy())
                count += 1
                if count % 200 == 0:
                    print(f"  {count} tensors written...")

    return count


def main() -> None:
    args = parse_args()
    merged_dir = Path(args.merged_dir)
    out_path = Path(args.output)

    if not merged_dir.exists():
        raise FileNotFoundError(f"Merge directory not found: {merged_dir}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load configs
    tc, tk = load_configs(merged_dir)
    # Load full config (not just text_config) for vocab_size
    with open(merged_dir / "config.json") as f:
        config = json.load(f)
    nl = tc.get("num_hidden_layers", 64)

    if not args.skip_verify:
        idx_path = merged_dir / "model.safetensors.index.json"
        if not idx_path.exists():
            raise FileNotFoundError(
                f"Safetensors index not found: {idx_path}. "
                "Run merge_lora.py first, or use --skip-verify."
            )

    print(f"QWEN3NEXT: {nl} layers, hs={tc['hidden_size']}, "
          f"ff={tc.get('intermediate_size', '?')}, ctx={tc.get('max_position_embeddings', '?')}")

    # Use actual layer count if block_count not overridden
    block_count = args.block_count if args.block_count != 64 else nl
    print(f"block_count: {block_count} (config says {nl})")

    # Build
    dtype = torch.float32 if args.dtype == "f32" else torch.float16
    gguf = GGUFWriter(str(out_path), arch=args.arch)
    write_metadata(gguf, tc, tk, config, block_count, merged_dir)

    mapping = build_mapping(block_count)
    print(f"Mapping: {len(mapping)} keys defined")

    count = write_tensors(gguf, merged_dir, mapping, dtype)
    print(f"{count} tensors written. Writing GGUF file...")

    gguf.write_header_to_file()
    gguf.write_kv_data_to_file()
    gguf.write_tensors_to_file()
    gguf.close()

    size_gb = os.path.getsize(out_path) / 1e9
    print(f"DONE: {out_path} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
