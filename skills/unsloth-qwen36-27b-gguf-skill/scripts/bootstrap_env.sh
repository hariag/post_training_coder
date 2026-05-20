#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-qwen36_unsloth_gguf}"
CONDA_BIN="${CONDA_BIN:-/root/anaconda3/bin/conda}"
PYPI_INDEX="${PYPI_INDEX:-}"

export PATH="$(dirname "$CONDA_BIN"):$PATH"

if ! command -v "$CONDA_BIN" >/dev/null 2>&1 && ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. Set CONDA_BIN=/path/to/conda" >&2
  exit 1
fi

CONDA_CMD="$CONDA_BIN"
if [ ! -x "$CONDA_CMD" ]; then
  CONDA_CMD="$(command -v conda)"
fi

"$CONDA_CMD" create -n "$ENV_NAME" python=3.11 -y

ENV_PY="$(dirname "$CONDA_CMD")/../envs/$ENV_NAME/bin/python"
ENV_PIP="$(dirname "$CONDA_CMD")/../envs/$ENV_NAME/bin/pip"

if [ ! -x "$ENV_PIP" ]; then
  echo "ERROR: could not find pip in created environment: $ENV_NAME" >&2
  exit 1
fi

PIP_ARGS=()
if [ -n "$PYPI_INDEX" ]; then
  PIP_ARGS=(-i "$PYPI_INDEX")
fi

"$ENV_PIP" install uv "${PIP_ARGS[@]}"
"$(dirname "$ENV_PIP")/uv" pip install unsloth --torch-backend=auto "${PIP_ARGS[@]}"

echo "Environment created: $ENV_NAME"
echo "Activate with: conda activate $ENV_NAME"
