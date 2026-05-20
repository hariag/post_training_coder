# Runbook: Qwen3.6-27B Unsloth → FP16 GGUF → Q4_K_M GGUF

This is the operator-facing runbook bundled with the skill.

## 0. Environment variables

```bash
export BASE_MODEL=/data16t/Qwen3.6-27B
export TRAIN_JSONL=/data16t/haria/post_training/final_train.jsonl
export WORK_DIR=/data16t/haria/post_training
export LORA_DIR=$WORK_DIR/model_final
export MERGED_DIR=$WORK_DIR/merged
export GGUF_DIR=$WORK_DIR/export/gguf
export LLAMA_CPP_DIR=/data16t/llama.cpp
export MAX_SEQ_LENGTH=8192
export LORA_RANK=64
export LORA_ALPHA=32
export EPOCHS=3
export LR=2e-4
export BATCH_SIZE=1
export GRAD_ACCUM=8
export MIN_QUALITY_SCORE=3.0
export OLLAMA_MODEL=qwen3.6-27b-post-q4
mkdir -p "$WORK_DIR" "$GGUF_DIR"
```

## 1. Pre-flight (speed + stability)

```bash
# Stop serving process before training to release GPU memory
pkill -f "sglang serve" || true
sleep 3
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

## 2. Bootstrap

```bash
bash scripts/bootstrap_env.sh qwen36_unsloth_gguf
conda activate qwen36_unsloth_gguf
```

## 3. Train (balanced profile)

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

`scripts/train_lora.py` now writes `train_summary.json` under `$LORA_DIR` for status tracking.

## 4. Merge

```bash
python scripts/merge_lora.py \
  --base-model "$BASE_MODEL" \
  --lora-dir "$LORA_DIR" \
  --merged-dir "$MERGED_DIR" \
  --dtype bf16 \
  --device-map cpu
```

## 5. Convert + validate FP16, then quantize Q4

```bash
bash scripts/convert_and_quantize.sh "$MERGED_DIR" "$GGUF_DIR" "$LLAMA_CPP_DIR"
```

Accuracy-first mode (skip Q4 until FP16 behavior is confirmed):

```bash
SKIP_Q4=1 bash scripts/convert_and_quantize.sh "$MERGED_DIR" "$GGUF_DIR" "$LLAMA_CPP_DIR"
```

## 6. Validate Q4_K_M and import into Ollama

```bash
python scripts/validate_gguf.py \
  --gguf "$GGUF_DIR/qwen3.6-27b-post-Q4_K_M.gguf" \
  --expect-key qwen35.block_count \
  --expect-int qwen35.block_count=64

cat > "$GGUF_DIR/Modelfile" << EOF
FROM $GGUF_DIR/qwen3.6-27b-post-Q4_K_M.gguf
PARAMETER temperature 0
PARAMETER num_ctx 32768
EOF

ollama create "$OLLAMA_MODEL" -f "$GGUF_DIR/Modelfile"
bash scripts/ollama_smoke_test.sh "$OLLAMA_MODEL"
```

## 7. Minimum report checklist

```bash
python scripts/status_update.py \
  --lora-dir "$LORA_DIR" \
  --merged-dir "$MERGED_DIR" \
  --gguf-dir "$GGUF_DIR"
```

- Base model path
- Training data path and sample count
- LoRA output path and size
- Merged output path, shard count, and size
- FP16 GGUF path, size, metadata result, smoke result
- Q4_K_M GGUF path, size, metadata result, smoke result
- Ollama model name
- Any patches applied
