---
name: unsloth-qwen36-27b-gguf
description: >
  Use this skill when the user wants to post-train Qwen3.6-27B with Unsloth LoRA/SFT,
  merge adapters, export FP16 GGUF, validate/alignment-check FP16 GGUF, quantize to
  Q4_K_M GGUF, validate/alignment-check Q4 GGUF, and import/test with Ollama or llama.cpp.
  Prefer this skill for requests mentioning Unsloth, Qwen3.6-27B, GGUF, FP16 GGUF,
  Q4 GGUF, Q4_K_M, Ollama, llama.cpp conversion, post-training, LoRA merge, or
  "先 FP16 对齐再 Q4 对齐".
---

# Unsloth Qwen3.6-27B Post-Training → FP16 GGUF → Q4_K_M GGUF Skill

## Purpose

Run a reproducible pipeline for:

1. Fine-tuning / post-training Qwen3.6-27B with Unsloth LoRA SFT.
2. Merging LoRA adapters into a full Hugging Face safetensors checkpoint.
3. Converting the merged checkpoint to FP16 GGUF.
4. Validating FP16 GGUF before any quantization.
5. Quantizing FP16 GGUF to Q4_K_M GGUF.
6. Validating Q4_K_M GGUF against the FP16 GGUF and/or merged model.
7. Importing into Ollama or testing with llama.cpp.

This skill is intentionally conservative. The mandatory rule is:

> Never quantize before the FP16 GGUF has loaded and passed sanity/alignment checks.

## Operating principles

- Use a clean Python/Conda environment. Do not reuse a messy serving or previous training environment.
- Import `unsloth` / `FastLanguageModel` before `trl` and before most `transformers` imports in training scripts.
- For Qwen3.6-27B local weights, prefer:
  - `FastLanguageModel`
  - `load_in_4bit=False`
  - `dtype=None`
  - `trust_remote_code=True`
  - `use_exact_model_name=True`
  - `local_files_only=True`
- Treat Qwen3.6-27B as `model_type: qwen3_5` when llama.cpp/Ollama metadata refers to Qwen35/Qwen3.5-compatible internals.
- Prefer llama.cpp official tooling for GGUF conversion and quantization:
  - `convert_hf_to_gguf.py`
  - `llama-quantize`
- Do not hand-write a GGUF converter unless the user explicitly asks for converter development.
- Store large model artifacts under a data disk such as `/data16t`, not under `/` or `/root`.
- Validate every stage with deterministic smoke prompts and a small task-oriented evaluation set.

## Required user/project inputs

Before acting, identify these values from the user's request, repository, environment variables, or existing files.

| Variable | Meaning | Default / known good value |
|---|---|---|
| `BASE_MODEL` | Local Qwen3.6-27B HF checkpoint | `/data16t/Qwen3.6-27B` |
| `TRAIN_JSONL` | SFT training JSONL | `data.jsonl` |
| `WORK_DIR` | Pipeline output root | `/data16t/haria/post_training` |
| `LORA_DIR` | Adapter output | `$WORK_DIR/model_final` |
| `MERGED_DIR` | Merged HF model | `$WORK_DIR/merged` |
| `GGUF_DIR` | GGUF output directory | `$WORK_DIR/export/gguf` |
| `LLAMA_CPP_DIR` | llama.cpp source tree | `/data16t/llama.cpp` |
| `MAX_SEQ_LENGTH` | Training context | use explicit user value; otherwise `8192` |
| `LORA_RANK` | LoRA rank | `64` |
| `LORA_ALPHA` | LoRA alpha | `32` |
| `EPOCHS` | Training epochs | `3` |
| `LR` | Learning rate | `2e-4` |
| `BATCH_SIZE` | Per-device train batch size | `1` |
| `GRAD_ACCUM` | Gradient accumulation | `8` |
| `MIN_QUALITY_SCORE` | Quality floor for training rows | `3.0` |
| `OLLAMA_MODEL` | Ollama import name | `qwen3.6-27b-post-q4` |

If a required path is missing, inspect the repo and shell environment first. Ask a follow-up only when the base model or training data cannot be inferred.

## Expected dataset format

Accept JSONL where each row is either:

```json
{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
```

or:

```json
{"text":"already formatted chat text"}
```

For `messages`, always convert with:

```python
tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
```

Do not train on raw tool logs, API keys, secrets, or extremely noisy terminal output. If preprocessing is in scope, remove secrets, collapse huge logs, keep failure-analysis traces, and preserve high-quality multi-turn coding/agent trajectories.

## Workflow

### 1. Pre-flight and prepare a clean environment

Use `scripts/bootstrap_env.sh` as the default pattern.

Minimum expected environment:

```bash
conda create -n qwen36_unsloth_gguf python=3.11 -y
conda activate qwen36_unsloth_gguf
pip install uv
uv pip install unsloth --torch-backend=auto
```

When using China mainland mirrors, set the index URL explicitly. When working offline with local model weights, set:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

Before training on a shared GPU host (as done on 10.10.0.180), stop serving processes first to free VRAM:

```bash
pkill -f "sglang serve" || true
sleep 3
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

### 2. Train LoRA with Unsloth

Use `scripts/train_lora.py`.

The script supports `--profile accuracy|balanced|speed` and emits `train_summary.json`.
Default recommendation: `balanced`.

Recommended command:

```bash
python scripts/train_lora.py \
  --base-model "$BASE_MODEL" \
  --train-jsonl "$TRAIN_JSONL" \
  --output-dir "$LORA_DIR" \
  --profile balanced \
  --max-seq-length "$MAX_SEQ_LENGTH" \
  --min-quality-score "$MIN_QUALITY_SCORE" \
  --lora-rank "$LORA_RANK" \
  --lora-alpha "$LORA_ALPHA" \
  --epochs "$EPOCHS" \
  --learning-rate "$LR" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --target-modules qkv-mlp
```

Hard checks after training:

```bash
test -f "$LORA_DIR/adapter_config.json"
test -f "$LORA_DIR/adapter_model.safetensors" -o -f "$LORA_DIR/adapter_model.bin"
test -f "$LORA_DIR/tokenizer_config.json" -o -f "$LORA_DIR/tokenizer.json"
```

### 3. Merge LoRA into HF safetensors

Use `scripts/merge_lora.py`.

```bash
python scripts/merge_lora.py \
  --base-model "$BASE_MODEL" \
  --lora-dir "$LORA_DIR" \
  --merged-dir "$MERGED_DIR" \
  --dtype bf16 \
  --device-map cpu
```

Hard checks after merge:

```bash
test -f "$MERGED_DIR/config.json"
ls "$MERGED_DIR"/model-*.safetensors >/dev/null
test -f "$MERGED_DIR/model.safetensors.index.json" -o -f "$MERGED_DIR/model.safetensors"
test -f "$MERGED_DIR/tokenizer.json" -o -f "$MERGED_DIR/tokenizer_config.json"
```

Optional but recommended: run a short Transformers inference test on `$MERGED_DIR` before GGUF conversion.

### 4. Convert merged HF model to FP16 GGUF

Use `scripts/convert_and_quantize.sh` for stage/timing output and safe patch/validation ordering:

```bash
bash scripts/convert_and_quantize.sh "$MERGED_DIR" "$GGUF_DIR" "$LLAMA_CPP_DIR"
```

When accuracy validation is the priority, run FP16-only first:

```bash
SKIP_Q4=1 bash scripts/convert_and_quantize.sh "$MERGED_DIR" "$GGUF_DIR" "$LLAMA_CPP_DIR"
```

Manual official llama.cpp conversion (fallback):

```bash
cd "$LLAMA_CPP_DIR"
python3 convert_hf_to_gguf.py "$MERGED_DIR" \
  --outfile "$GGUF_DIR/qwen3.6-27b-post-F16.gguf" \
  --outtype f16
```

If Qwen3.6 metadata is written as Qwen35/Qwen3.5 internals, inspect `qwen35.block_count`. If the converter writes `65` while the real decoder layer count is `64`, patch it before validation/quantization:

```bash
python scripts/patch_qwen35_block_count.py \
  --gguf "$GGUF_DIR/qwen3.6-27b-post-F16.gguf" \
  --expected 64
```

Do not apply the patch blindly to unrelated model families.

### 5. Validate/alignment-check FP16 GGUF

This stage is mandatory.

Run at least:

```bash
python scripts/validate_gguf.py \
  --gguf "$GGUF_DIR/qwen3.6-27b-post-F16.gguf" \
  --expect-key qwen35.block_count \
  --expect-int qwen35.block_count=64
```

Then run a loader test with llama.cpp when the current build supports the model:

```bash
"$LLAMA_CPP_DIR/build/bin/llama-cli" \
  -m "$GGUF_DIR/qwen3.6-27b-post-F16.gguf" \
  -p "2+2=" \
  -n 8 \
  --temp 0
```

If llama.cpp cannot load this Qwen3.6/Qwen35 architecture but Ollama can, use Ollama for smoke validation. Still inspect GGUF metadata first.

FP16 alignment pass criteria:

- File exists and size is plausible for 27B FP16, typically around 50+ GB.
- GGUF metadata includes tokenizer and architecture keys.
- `block_count` is correct for the model.
- Loader does not crash on a short deterministic prompt.
- A small prompt set returns non-empty coherent answers.
- If comparing to merged HF output, differences are acceptable at wording level, but catastrophic formatting, repeated garbage, or tokenizer failure is not acceptable.

If FP16 validation fails, stop. Do not quantize.

### 6. Quantize FP16 GGUF to Q4_K_M

Build `llama-quantize`:

```bash
cd "$LLAMA_CPP_DIR"
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j --target llama-quantize
```

If CUDA build fails and speed is not critical, build CPU quantizer:

```bash
cmake -B build
cmake --build build -j --target llama-quantize
```

Quantize:

```bash
"$LLAMA_CPP_DIR/build/bin/llama-quantize" \
  "$GGUF_DIR/qwen3.6-27b-post-F16.gguf" \
  "$GGUF_DIR/qwen3.6-27b-post-Q4_K_M.gguf" \
  Q4_K_M
```

Expected output is roughly 15-16 GB for Qwen3.6-27B Q4_K_M, depending on metadata and quantization variant.

### 7. Validate/alignment-check Q4_K_M GGUF

Run metadata validation:

```bash
python scripts/validate_gguf.py \
  --gguf "$GGUF_DIR/qwen3.6-27b-post-Q4_K_M.gguf" \
  --expect-key qwen35.block_count \
  --expect-int qwen35.block_count=64
```

Run inference validation through Ollama or llama.cpp.

Ollama import:

```bash
cat > "$GGUF_DIR/Modelfile" << EOF
FROM $GGUF_DIR/qwen3.6-27b-post-Q4_K_M.gguf
PARAMETER temperature 0
PARAMETER num_ctx 32768
EOF

ollama create "$OLLAMA_MODEL" -f "$GGUF_DIR/Modelfile"
```

Smoke test:

```bash
bash scripts/ollama_smoke_test.sh "$OLLAMA_MODEL"
```

Q4 alignment pass criteria:

- Q4 file exists and size is plausible, typically around 15-16 GB for Qwen3.6-27B Q4_K_M.
- Model imports into Ollama or loads in llama.cpp.
- Deterministic arithmetic and short coding prompts return coherent answers.
- Compared with FP16 GGUF, the Q4 model may differ in wording but must not collapse, repeat indefinitely, ignore instructions, or break chat formatting.
- If a benchmark/eval set exists, record pass/fail deltas.

### 8. Produce a final run report

Always finish with a concise report containing:

```bash
python scripts/status_update.py \
  --lora-dir "$LORA_DIR" \
  --merged-dir "$MERGED_DIR" \
  --gguf-dir "$GGUF_DIR"
```

```markdown
# Qwen3.6-27B Unsloth → GGUF Pipeline Report

## Inputs
- Base model:
- Training data:
- Work dir:
- llama.cpp commit:
- Hardware:

## Training
- LoRA rank / alpha:
- max_seq_length:
- batch / grad_accum:
- epochs:
- output:

## Merge
- merged path:
- shard count:
- size:

## FP16 GGUF
- path:
- size:
- metadata checks:
- loader/smoke result:
- alignment verdict:

## Q4_K_M GGUF
- path:
- size:
- metadata checks:
- Ollama/llama.cpp result:
- alignment verdict:

## Issues fixed
- e.g. block_count patched 65 → 64

## Remaining risks
- e.g. Qwen3.6 support depends on current Ollama/llama.cpp build
```

## Failure handling

### Unsloth load errors

Use this pattern:

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=False,
    dtype=None,
    trust_remote_code=True,
    use_exact_model_name=True,
    local_files_only=True,
)
```

Avoid:

- `FastModel` for this flow unless explicitly proven working.
- `load_in_16bit=True`.
- Importing `trl` before `unsloth`.

### GGUF conversion errors

Default response:

1. Confirm the merged HF directory has `config.json`, safetensors, tokenizer files, and generation config if available.
2. Use `convert_hf_to_gguf.py`; do not hand-write GGUF.
3. Install llama.cpp Python requirements in the same environment used for conversion.
4. Inspect metadata with `validate_gguf.py`.
5. Patch only the specific `qwen35.block_count` issue if present.

### Quantization errors

Default response:

1. Confirm FP16 GGUF passed validation.
2. Build `llama-quantize` from the same llama.cpp checkout.
3. Prefer binary `llama-quantize`, not `llama-cpp-python` quantization APIs.
4. If CUDA build fails, use CPU quantization as fallback.

### Ollama disk issues

If `/root/.ollama` fills `/`, move the model store or clean it before import. Do not place 50+ GB artifacts on the root filesystem.

## Definition of done

The task is complete only when the user receives:

- A valid LoRA adapter directory.
- A merged HF safetensors directory.
- A validated FP16 GGUF.
- A validated Q4_K_M GGUF.
- The exact commands used.
- A final report with paths, sizes, checks, and pass/fail results.
- Clear statement of any unresolved compatibility issue.
