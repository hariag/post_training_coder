#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TS_START="$(date +%s)"

MERGED_DIR="${MERGED_DIR:-${1:-}}"
GGUF_DIR="${GGUF_DIR:-${2:-}}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${3:-/data16t/llama.cpp}}"
MODEL_PREFIX="${MODEL_PREFIX:-qwen3.6-27b-post}"
BLOCK_COUNT="${BLOCK_COUNT:-64}"
SKIP_REQS="${SKIP_REQS:-0}"
SKIP_Q4="${SKIP_Q4:-0}"
CMAKE_CUDA_COMPILER="${CMAKE_CUDA_COMPILER:-/usr/local/cuda/bin/nvcc}"

if [ -z "$MERGED_DIR" ] || [ -z "$GGUF_DIR" ]; then
  echo "Usage: MERGED_DIR=/path/merged GGUF_DIR=/path/gguf LLAMA_CPP_DIR=/path/llama.cpp $0" >&2
  echo "Or: $0 /path/merged /path/gguf [/path/llama.cpp]" >&2
  exit 1
fi

stage() { echo; echo "[stage] $*"; }
elapsed() { echo "$(( $(date +%s) - TS_START ))s"; }

mkdir -p "$GGUF_DIR"

if [ ! -d "$LLAMA_CPP_DIR" ]; then
  stage "clone llama.cpp"
  git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR" --depth 1
fi

cd "$LLAMA_CPP_DIR"
if [ "$SKIP_REQS" != "1" ]; then
  stage "install llama.cpp python requirements"
  python3 -m pip install -r requirements.txt
fi

FP16_GGUF="$GGUF_DIR/${MODEL_PREFIX}-F16.gguf"
Q4_GGUF="$GGUF_DIR/${MODEL_PREFIX}-Q4_K_M.gguf"

stage "convert HF -> FP16 GGUF"
python3 convert_hf_to_gguf.py "$MERGED_DIR" \
  --outfile "$FP16_GGUF" \
  --outtype f16

stage "patch qwen35.block_count (safe)"
python3 "$BASE_DIR/scripts/patch_qwen35_block_count.py" \
  --gguf "$FP16_GGUF" \
  --backup \
  --expected "$BLOCK_COUNT"

stage "validate FP16 GGUF metadata"
python3 "$BASE_DIR/scripts/validate_gguf.py" \
  --gguf "$FP16_GGUF" \
  --expect-key qwen35.block_count \
  --expect-int "qwen35.block_count=$BLOCK_COUNT"

if [ "$SKIP_Q4" != "1" ]; then
  stage "build llama-quantize (CUDA preferred)"
  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$CMAKE_CUDA_COMPILER" || cmake -B build
  cmake --build build -j --target llama-quantize

  stage "quantize FP16 -> Q4_K_M"
  "$LLAMA_CPP_DIR/build/bin/llama-quantize" "$FP16_GGUF" "$Q4_GGUF" Q4_K_M

  stage "validate Q4 GGUF metadata"
  python3 "$BASE_DIR/scripts/validate_gguf.py" \
    --gguf "$Q4_GGUF" \
    --expect-key qwen35.block_count \
    --expect-int "qwen35.block_count=$BLOCK_COUNT"
fi

echo "FP16 GGUF: $FP16_GGUF"
if [ "$SKIP_Q4" = "1" ]; then
  echo "Q4_K_M GGUF: skipped (SKIP_Q4=1)"
else
  echo "Q4_K_M GGUF: $Q4_GGUF"
fi
echo "Total elapsed: $(elapsed)"
