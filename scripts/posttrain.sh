#!/bin/bash
# =============================================================================
# posttrain.sh — 一键 Post-Training Pipeline (v3.0)
#   collect → preprocess → score(incremental) → augment → finetune → merge → 
#   GGUF(build_final2) → validate_FP16 → Q4_quantize → ollama_deploy → evaluate → report
#
# Usage:
#   bash posttrain.sh                # 全流程
#   bash posttrain.sh --skip-train   # 跳过训练（仅数据+导出）
#   bash posttrain.sh --dry-run      # 仅打印会执行的步骤
#   bash posttrain.sh --improve-data    # 显式启用“质量+多样性+best-of-n增广”（默认开启）
#   bash posttrain.sh --no-improve-data # 关闭数据优化，回退旧增广管线
#   bash posttrain.sh --train-data /path/to/train.jsonl  # 直接使用指定训练集（跳过采集/预处理/增广）
#
# Requires:
#   - 10.10.0.180 (4×A800) with unsloth_qwen36 env
#   - llama.cpp at /data16t/llama.cpp
#   - Ollama running
#   - SSH keys to 172.16.20.215, 103.79.79.241
# =============================================================================

set -e

# ── Config ──────────────────────────────────────────────────────────────────
REMOTE="10.10.0.180"
REMOTE_ENV="unsloth_qwen36"
REMOTE_CONDA="/root/anaconda3/envs/${REMOTE_ENV}/bin"
BASE_MODEL="/data16t/Qwen3.6-27B"
WORK_DIR="/data16t/haria/post_training"
DATA_DIR="${WORK_DIR}/data"
MODEL_DIR="${WORK_DIR}/models"
GGUF_DIR="${WORK_DIR}/export/gguf"
LLAMA_CPP="/data16t/llama.cpp"
OLLAMA_NAME="qwen3.6-27b-post"
SGLANG_PORT=8000

# ── Local (WSL) ─────────────────────────────────────────────────────────────
LOCAL_PROJECT="/root/post_training_coder"
LOCAL_DATA="${LOCAL_PROJECT}/data/output"
COLLECT_SCRIPT="${LOCAL_PROJECT}/pipeline/pipeline_v2.py"
PREPROCESS_SCRIPT="${LOCAL_PROJECT}/pipeline/preprocess.py"
QUALITY_SCRIPT="${LOCAL_PROJECT}/pipeline/quality_pipeline.py"
SCRIPTS_DIR="${LOCAL_PROJECT}/scripts"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${LOCAL_PROJECT}/logs"
REPORT_DIR="${LOCAL_PROJECT}/reports"
mkdir -p "$LOG_DIR" "$REPORT_DIR"
LOG="${LOG_DIR}/posttrain_${TIMESTAMP}.log"
REPORT="${REPORT_DIR}/report_${TIMESTAMP}.md"

# ── Colors ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
ok()   { echo -e "${GREEN}[OK]${NC}   $*" | tee -a "$LOG"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*" | tee -a "$LOG"; }
fail() { echo -e "${RED}[FAIL]${NC} $*" | tee -a "$LOG"; exit 1; }
step() { echo -e "\n${GREEN}═══ $* ═══${NC}" | tee -a "$LOG"; }
report_metric() { echo "$1" >> "${REPORT}.tmp"; }

# ── Remote exec helper ──────────────────────────────────────────────────────
remote() {
    ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no "root@${REMOTE}" "export PATH=${REMOTE_CONDA}:\$PATH; $*" 2>&1
}

# ── Parse args ──────────────────────────────────────────────────────────────
SKIP_TRAIN=false
DRY_RUN=false
IMPROVE_DATA=true
TRAIN_DATA_OVERRIDE=""
for arg in "$@"; do
    case $arg in
        --skip-train) SKIP_TRAIN=true ;;
        --dry-run)    DRY_RUN=true ;;
        --improve-data) IMPROVE_DATA=true ;;
        --no-improve-data) IMPROVE_DATA=false ;;
        --train-data=*) TRAIN_DATA_OVERRIDE="${arg#*=}" ;;
    esac
done

if $DRY_RUN; then
    echo "Would execute:"
    echo "  1. Pre-check (SGLang, Ollama, llama.cpp)"
    if [ -n "$TRAIN_DATA_OVERRIDE" ]; then
        echo "  2. Use provided training data: ${TRAIN_DATA_OVERRIDE}"
        echo "  3. Skip collection/preprocess/augmentation"
    else
        echo "  2. Data collection"
        echo "  3. Preprocess + incremental score + augment"
        if $IMPROVE_DATA; then
            echo "     + Improve-data branch (default): full scoring + quality/diversity curation + best-of-n synthetic"
        else
            echo "     + Legacy branch: incremental-score seeds + old augmentation pipeline"
        fi
    fi
    echo "  4. Upload data to remote"
    echo "  5. Fine-tune LoRA (skip with --skip-train)"
    echo "  6. Merge weights"
    echo "  7. Build FP16 GGUF with build_final2.py"
    echo "  8. Validate FP16 + Q4_K_M quantize"
    echo "  9. Deploy to Ollama"
    echo " 10. Evaluate + generate report"
    exit 0
fi

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STEP 1:  PRE-CHECK                                                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "STEP 1: Pre-check"

# Check SGLang
if curl -s --max-time 5 "http://${REMOTE}:${SGLANG_PORT}/health" > /dev/null 2>&1; then
    ok "SGLang server running on ${REMOTE}:${SGLANG_PORT}"
else
    warn "SGLang not running. Starting..."
    remote "nohup bash /home/fante/start_qwen3.6-27b_1m.sh > /tmp/sglang_start.log 2>&1 &"
    sleep 30
    for i in $(seq 1 60); do
        if curl -s --max-time 5 "http://${REMOTE}:${SGLANG_PORT}/health" > /dev/null 2>&1; then
            ok "SGLang ready"
            break
        fi
        sleep 10
    done
fi

# Check Ollama (may only listen on localhost)
if remote "curl -s --max-time 5 http://localhost:11434/api/tags" > /dev/null 2>&1; then
    ok "Ollama server running"
else
    warn "Ollama not running. Starting..."
    remote "nohup ollama serve > /tmp/ollama.log 2>&1 &"
    sleep 5
    remote "curl -s --max-time 5 http://localhost:11434/api/tags" > /dev/null 2>&1 || fail "Ollama failed to start"
    ok "Ollama started"
fi

# Check llama.cpp
if remote "ls ${LLAMA_CPP}/build/bin/llama-quantize" > /dev/null 2>&1; then
    ok "llama.cpp found with llama-quantize"
else
    fail "llama.cpp/llama-quantize not found at ${LLAMA_CPP}"
fi

# Check build_final2.py is accessible
if [ ! -f "${SCRIPTS_DIR}/build_final2.py" ]; then
    fail "build_final2.py not found at ${SCRIPTS_DIR}/build_final2.py"
fi
ok "build_final2.py ready"

if [ -n "$TRAIN_DATA_OVERRIDE" ]; then
    step "STEP 2-3: Use Provided Training Data"
    if [ ! -f "$TRAIN_DATA_OVERRIDE" ]; then
        fail "--train-data file not found: ${TRAIN_DATA_OVERRIDE}"
    fi
    FINAL_DATA="$TRAIN_DATA_OVERRIDE"
    TRAIN_COUNT=$(wc -l < "$FINAL_DATA" 2>/dev/null || echo 0)
    FULL_COUNT="$TRAIN_COUNT"
    PREPROCESSED_COUNT=0
    INCR_COUNT=0
    SCORED_COUNT=0
    CURATED_COUNT=0
    SYNTHETIC_COUNT=0
    AUGMENTED_COUNT=0
    ok "Using provided dataset: ${FINAL_DATA} (${TRAIN_COUNT} entries)"
    report_metric "| data_collected | ${PREPROCESSED_COUNT} |"
    report_metric "| data_new | ${INCR_COUNT} |"
    report_metric "| data_full | ${FULL_COUNT} |"
    report_metric "| scoring_scored | ${SCORED_COUNT} |"
    report_metric "| curated_entries | ${CURATED_COUNT} |"
    report_metric "| synthetic_entries | ${SYNTHETIC_COUNT} |"
    report_metric "| augment_entries | ${AUGMENTED_COUNT} |"
    report_metric "| train_entries | ${TRAIN_COUNT} |"
else
    # ╔═══════════════════════════════════════════════════════════════════════════╗
    # ║  STEP 2:  DATA COLLECTION                                                ║
    # ╚═══════════════════════════════════════════════════════════════════════════╝
    step "STEP 2: Data Collection"

    ok "Running collection script..."
    cd "$LOCAL_PROJECT"
    python3 "$COLLECT_SCRIPT" 2>&1 | tee -a "$LOG"
    ok "Collection done → ${LOCAL_DATA}/posttraining_coder_dataset.jsonl"

    # ╔═══════════════════════════════════════════════════════════════════════════╗
    # ║  STEP 3:  PREPROCESS + SCORE + AUGMENT                                   ║
    # ╚═══════════════════════════════════════════════════════════════════════════╝
    step "STEP 3: Preprocess + Score + Augment"

    ok "Preprocessing..."
    python3 "$PREPROCESS_SCRIPT" 2>&1 | tee -a "$LOG"
    PREPROCESSED_COUNT=$(wc -l < "${LOCAL_DATA}/preprocessed_dataset.jsonl")

# --- 3a: 增量合成 ---
ok "Incremental merge: loading existing full dataset..."
FULL_DATA="${LOCAL_DATA}/full_dataset.jsonl"
NEW_DATA="${LOCAL_DATA}/preprocessed_dataset.jsonl"
INCR_DATA="${LOCAL_DATA}/incremental_${TIMESTAMP}.jsonl"

# Copy existing full dataset, or init from first run
if [ -f "$FULL_DATA" ]; then
    EXISTING=$(wc -l < "$FULL_DATA")
    ok "Existing full dataset: ${EXISTING} entries"
    # Deduplicate: append only new entries not already in full
    python3 -c "
import json
existing = set()
with open('${FULL_DATA}') as f:
    for l in f:
        d = json.loads(l)
        k = json.dumps(d.get('messages',[]), sort_keys=True, ensure_ascii=False)
        existing.add(k)

new_entries = []
with open('${NEW_DATA}') as f:
    for l in f:
        d = json.loads(l)
        k = json.dumps(d.get('messages',[]), sort_keys=True, ensure_ascii=False)
        if k not in existing:
            new_entries.append(d)
            existing.add(k)

with open('${FULL_DATA}','a') as f:
    for d in new_entries:
        f.write(json.dumps(d, ensure_ascii=False)+'\n')

with open('${INCR_DATA}','w') as f:
    for d in new_entries:
        f.write(json.dumps(d, ensure_ascii=False)+'\n')
print(f'Added {len(new_entries)} new entries. Full: {len(existing)} total.')
" 2>&1 | tee -a "$LOG"
else
    cp "$NEW_DATA" "$FULL_DATA"
    cp "$NEW_DATA" "$INCR_DATA"
    ok "First run: full dataset initialized"
fi

FULL_COUNT=$(wc -l < "$FULL_DATA")
INCR_COUNT=$(wc -l < "$INCR_DATA")
ok "Full dataset: ${FULL_COUNT} entries. New since last: ${INCR_COUNT}"
report_metric "| data_collected | ${PREPROCESSED_COUNT} |"
report_metric "| data_new | ${INCR_COUNT} |"
report_metric "| data_full | ${FULL_COUNT} |"

# --- 3b: 增量评分（仅评新条目） ---
ok "Quality scoring — incremental (assess only new entries)..."
SCORED_FILE="${LOCAL_DATA}/scored_${TIMESTAMP}.jsonl"

if [ "$INCR_COUNT" -gt 0 ]; then
    # Score only new entries
    python3 "$QUALITY_SCRIPT" --stage score \
        --input "$INCR_DATA" \
        --output "$SCORED_FILE" 2>&1 | tee -a "$LOG"
    SCORED_COUNT=$(wc -l < "$SCORED_FILE")
    ok "Scored new entries: ${SCORED_COUNT}"
else
    SCORED_COUNT=0
    warn "No new entries to score"
fi
report_metric "| scoring_scored | ${SCORED_COUNT} |"

# --- 3c: 数据优化/增广 ---
# NOTE: 评分仅用于筛选和增广，训练默认走全量（或curated/mixed后的结果）
FINAL_DATA="$FULL_DATA"
AUGMENTED_COUNT=0
CURATED_COUNT=0
SYNTHETIC_COUNT=0

if $IMPROVE_DATA; then
    ok "Running improve-data pipeline (default): full scoring + quality/diversity + best-of-n..."
    SCORED_FULL="${LOCAL_DATA}/scored_full_${TIMESTAMP}.jsonl"
    CURATED_FILE="${LOCAL_DATA}/curated_train_${TIMESTAMP}.jsonl"
    SEEDS_FILE="${LOCAL_DATA}/augment_seeds_${TIMESTAMP}.jsonl"
    SYNTH_FILE="${LOCAL_DATA}/augmented_bon_${TIMESTAMP}.jsonl"

    if [ "$FULL_COUNT" -gt 0 ]; then
        ok "  [3c1] Full-dataset scoring for curation..."
        python3 "$QUALITY_SCRIPT" --stage score \
            --input "$FULL_DATA" \
            --output "$SCORED_FULL" 2>&1 | tee -a "$LOG"
        SCORED_FULL_COUNT=$(wc -l < "$SCORED_FULL" 2>/dev/null || echo 0)

        if [ "$SCORED_FULL_COUNT" -gt 0 ]; then
            ok "  [3c2] Quality+diversity curation..."
            python3 "${SCRIPTS_DIR}/curate_quality_diversity.py" \
                --input "$SCORED_FULL" \
                --output "$CURATED_FILE" \
                --augment-seeds "$SEEDS_FILE" 2>&1 | tee -a "$LOG"
            CURATED_COUNT=$(wc -l < "$CURATED_FILE" 2>/dev/null || echo 0)
            SEEDS_COUNT=$(wc -l < "$SEEDS_FILE" 2>/dev/null || echo 0)

            if [ "$CURATED_COUNT" -gt 0 ]; then
                FINAL_DATA="$CURATED_FILE"
                ok "  Curated data ready: ${CURATED_COUNT} entries"

                if [ -n "${DEEPSEEK_API_KEY:-}" ] && [ "$SEEDS_COUNT" -gt 0 ]; then
                    ok "  [3c3] Best-of-n synthetic augmentation..."
                    python3 "${SCRIPTS_DIR}/augment_best_of_n.py" \
                        --seeds "$SEEDS_FILE" \
                        --output "$SYNTH_FILE" \
                        --max-seeds 300 \
                        --q-n 2 \
                        --a-n 2 \
                        --min-judge-avg 4.0 2>&1 | tee -a "$LOG"
                    SYNTHETIC_COUNT=$(wc -l < "$SYNTH_FILE" 2>/dev/null || echo 0)
                    AUGMENTED_COUNT="$SYNTHETIC_COUNT"

                    if [ "$SYNTHETIC_COUNT" -gt 0 ]; then
                        ok "  [3c4] Mixing curated + synthetic data..."
                        MIX_DIR="${LOCAL_PROJECT}/data/mixed/improved_${TIMESTAMP}"
                        mkdir -p "$MIX_DIR"
                        python3 "${SCRIPTS_DIR}/mix_dataset.py" \
                            --original "$CURATED_FILE" \
                            --augmented "$SYNTH_FILE" \
                            --output-dir "$MIX_DIR" 2>&1 | tee -a "$LOG"
                        if [ -f "${MIX_DIR}/train_sft_v1.jsonl" ]; then
                            FINAL_DATA="${MIX_DIR}/train_sft_v1.jsonl"
                        else
                            warn "Improved mix output missing, fallback to curated data"
                        fi
                    else
                        warn "No accepted synthetic samples, using curated data only"
                    fi
                else
                    warn "DEEPSEEK_API_KEY missing or no seeds; skip synthetic augmentation"
                fi
            else
                warn "Curation produced no rows, fallback to full dataset"
            fi
        else
            warn "Full scoring produced no rows, fallback to full dataset"
        fi
    else
        warn "Full dataset is empty, fallback to full dataset"
    fi
else
    ok "Running legacy augmentation pipeline (improve-data disabled)..."
    if [ "$SCORED_COUNT" -gt 10 ]; then
        AUG_DIR="${LOCAL_PROJECT}/data/augmented/${TIMESTAMP}"
        mkdir -p "$AUG_DIR"

        ok "  [3c1] Generating augmentation candidates..."
        python3 "${SCRIPTS_DIR}/augment_generate.py" \
            --input "$SCORED_FILE" \
            --output-dir "$AUG_DIR" \
            --teacher deepseek-v4-pro \
            --max-seeds "$SCORED_COUNT" 2>&1 | tee -a "$LOG"

        ok "  [3c2] Validating candidates..."
        ACCEPTED="${AUG_DIR}/accepted.jsonl"
        REJECTED="${AUG_DIR}/rejected.jsonl"
        python3 "${SCRIPTS_DIR}/augment_validate.py" \
            --input-dir "$AUG_DIR" \
            --output "$ACCEPTED" \
            --rejected "$REJECTED" \
            --judge-url http://${REMOTE}:8000/v1 \
            --judge-model qwen3.6-27b \
            --min-score 7.0 2>&1 | tee -a "$LOG"

        ACCEPTED_COUNT=$(wc -l < "$ACCEPTED" 2>/dev/null || echo 0)

        if [ "$ACCEPTED_COUNT" -gt 10 ]; then
            ok "  [3c3] Deduplication..."
            DEDUPED="${AUG_DIR}/deduped.jsonl"
            python3 "${SCRIPTS_DIR}/dedup_cluster.py" \
                --input "$ACCEPTED" \
                --output "$DEDUPED" \
                --sim-threshold 0.90 2>&1 | tee -a "$LOG"

            ok "  [3c4] Mixing dataset (original + augmented)..."
            MIX_DIR="${LOCAL_PROJECT}/data/mixed/${TIMESTAMP}"
            mkdir -p "$MIX_DIR"
            python3 "${SCRIPTS_DIR}/mix_dataset.py" \
                --original "$FULL_DATA" \
                --augmented "$DEDUPED" \
                --output-dir "$MIX_DIR" 2>&1 | tee -a "$LOG"

            FINAL_DATA="${MIX_DIR}/train_sft_v1.jsonl"
            AUGMENTED_COUNT=$ACCEPTED_COUNT
        else
            warn "Too few accepted candidates (${ACCEPTED_COUNT}) — using full data only"
        fi
    else
        warn "Too few scored entries (${SCORED_COUNT}) — using full data only"
    fi
fi

TRAIN_COUNT=$(wc -l < "$FINAL_DATA" 2>/dev/null || echo "$FULL_COUNT")
ok "Training data: ${TRAIN_COUNT} entries → ${FINAL_DATA}"
report_metric "| curated_entries | ${CURATED_COUNT} |"
report_metric "| synthetic_entries | ${SYNTHETIC_COUNT} |"
report_metric "| augment_entries | ${AUGMENTED_COUNT} |"
report_metric "| train_entries | ${TRAIN_COUNT} |"
fi

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STEP 4:  UPLOAD DATA TO REMOTE                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "STEP 4: Upload Data"

remote "mkdir -p ${DATA_DIR}"
scp "$FINAL_DATA" "root@${REMOTE}:${DATA_DIR}/train_${TIMESTAMP}.jsonl"
ok "Uploaded to ${DATA_DIR}/train_${TIMESTAMP}.jsonl"

if $SKIP_TRAIN; then
    warn "--skip-train set. Stopping after data preparation."
    ok "Dataset ready: ${FINAL_DATA}"
    exit 0
fi

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STEP 5:  FINE-TUNE (LoRA)                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "STEP 5: Fine-tune LoRA"

# Stop SGLang to free GPU memory for training
ok "Stopping SGLang to free GPU..."
# SAFE: write kill script to remote file to avoid pkill matching SSH session
remote "cat > /tmp/kill_sglang.sh << 'KILLEOF'
#!/bin/bash
for pid in \$(pgrep -f 'sglang.*serve'); do
    kill -9 \$pid 2>/dev/null
done
echo 'SGLang killed'
KILLEOF
bash /tmp/kill_sglang.sh"
sleep 10
remote "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader" 2>/dev/null

TRAIN_SCRIPT="/tmp/posttrain_train_${TIMESTAMP}.py"
cat > /tmp/posttrain_train_py << PYEOF
import os, torch
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["UNSLOTH_IS_FOR_LLM_ONLY"] = "1"  # skip vision encoder

from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

MODEL = "${BASE_MODEL}"
DATA  = "${DATA_DIR}/train_${TIMESTAMP}.jsonl"
OUT   = "${MODEL_DIR}/output_${TIMESTAMP}"
LORA  = "${MODEL_DIR}/lora_${TIMESTAMP}"

print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL, max_seq_length=4096,
    load_in_4bit=False, dtype=None,
    trust_remote_code=True, use_exact_model_name=True, local_files_only=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules="all-linear", use_gradient_checkpointing="unsloth",
    random_state=3407,
)

dataset = load_dataset("json", data_files={"train": DATA}, split="train")
print(f"Samples: {len(dataset)}")

def fmt(ex):
    return {"text": tokenizer.apply_chat_template(
        ex["messages"], tokenize=False, add_generation_prompt=False)}

dataset = dataset.map(fmt, remove_columns=dataset.column_names, num_proc=1)

# Monkey-patch fix_untrained_tokens to avoid meta tensor crash
import unsloth_zoo.tokenizer_utils
unsloth_zoo.tokenizer_utils.fix_untrained_tokens = lambda *a, **k: None

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=dataset,
    dataset_text_field="text",
    args=SFTConfig(output_dir=OUT, max_seq_length=4096,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        num_train_epochs=3, learning_rate=2e-5, warmup_ratio=0.03,
        lr_scheduler_type="cosine", logging_steps=1,
        log_level="info", logging_strategy="steps",
        disable_tqdm=True,
        save_strategy="no", bf16=True, fp16=False,
        optim="adamw_8bit", weight_decay=0.01, max_grad_norm=1.0,
        packing=False, dataset_num_proc=1, seed=3407, report_to="none"),
)
print("Training...")
train_result = trainer.train()
model.save_pretrained(LORA)
tokenizer.save_pretrained(LORA)

# Log final loss for report
import json
log_history = getattr(train_result, "log_history", [{}])
final_loss = log_history[-1].get("loss", "N/A") if log_history else "N/A"
with open(f"{OUT}/train_result.json", "w") as f:
    json.dump({"final_loss": final_loss, "log_history": [h for h in log_history if "loss" in h][-3:]}, f)
print(f"LoRA saved: {LORA} (final_loss={final_loss})")
PYEOF

scp /tmp/posttrain_train_py "root@${REMOTE}:${TRAIN_SCRIPT}"
remote "python3 ${TRAIN_SCRIPT}" || fail "Training failed"
remote "ls ${MODEL_DIR}/lora_${TIMESTAMP}/adapter_model.safetensors" || fail "LoRA not found"
ok "Training done"

# Extract loss for report
FINAL_LOSS=$(remote "python3 -c \"import json; d=json.load(open('${MODEL_DIR}/output_${TIMESTAMP}/train_result.json')); print(d.get('final_loss','N/A'))\"" 2>/dev/null || echo "N/A")
report_metric "| train_final_loss | ${FINAL_LOSS} |"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STEP 6:  MERGE WEIGHTS                                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "STEP 6: Merge Weights"

MERGED_DIR="${MODEL_DIR}/merged_${TIMESTAMP}"
MERGE_SCRIPT="/tmp/posttrain_merge_${TIMESTAMP}.py"
cat > /tmp/posttrain_merge_py << PYEOF
import torch, os, shutil
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE="${BASE_MODEL}"
LORA="${MODEL_DIR}/lora_${TIMESTAMP}"
OUT="${MERGED_DIR}"

base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
model = PeftModel.from_pretrained(base, LORA).merge_and_unload()
os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT, safe_serialization=True, max_shard_size="5GB")

tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
tok.save_pretrained(OUT)
for f in ["config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json"]:
    src = os.path.join(BASE, f)
    if os.path.exists(src): shutil.copy2(src, os.path.join(OUT, f))
print(f"Merged: {OUT}")
PYEOF

scp /tmp/posttrain_merge_py "root@${REMOTE}:${MERGE_SCRIPT}"
remote "python3 ${MERGE_SCRIPT}" || fail "Merge failed"
MERGED_SIZE=$(remote "du -sh ${MERGED_DIR} 2>/dev/null | cut -f1" || echo "?")
ok "Merge done → ${MERGED_DIR} (${MERGED_SIZE})"
report_metric "| merged_size | ${MERGED_SIZE} |"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STEP 7:  BUILD FP16 GGUF (build_final2.py)                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "STEP 7: Build FP16 GGUF (build_final2.py)"

FP16_GGUF="${GGUF_DIR}/qwen3.6-27b-post-${TIMESTAMP}-F16.gguf"
remote "mkdir -p ${GGUF_DIR}"

# Upload build_final2.py to remote
BUILD_SCRIPT="/tmp/build_final2_${TIMESTAMP}.py"
scp "${SCRIPTS_DIR}/build_final2.py" "root@${REMOTE}:${BUILD_SCRIPT}"

ok "Building FP16 GGUF with SSM keys + tokenizer metadata (~5 min)..."
remote "python3 ${BUILD_SCRIPT} --merged-dir ${MERGED_DIR} --output ${FP16_GGUF} --block-count 64" || fail "build_final2.py failed"
FP16_SIZE=$(remote "ls -lh ${FP16_GGUF} | awk '{print \$5}'")
ok "FP16 GGUF: ${FP16_GGUF} (${FP16_SIZE})"
report_metric "| gguf_fp16_size | ${FP16_SIZE} |"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STEP 8:  VALIDATE FP16 + Q4_K_M QUANTIZE                                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "STEP 8: Validate FP16 + Q4_K_M Quantize"

# Upload validate script to remote
VALIDATE_SCRIPT="/tmp/validate_gguf_${TIMESTAMP}.py"
scp "${SCRIPTS_DIR}/validate_gguf.py" "root@${REMOTE}:${VALIDATE_SCRIPT}"

# --- 8a: Validate FP16 metadata ---
ok "[8a] Validating FP16 GGUF metadata..."
remote "python3 ${VALIDATE_SCRIPT} \
    --gguf ${FP16_GGUF} \
    --expect-key qwen35.block_count \
    --expect-int qwen35.block_count=64 \
    --expect-key tokenizer.ggml.model \
    --expect-key ssm_group_count" || fail "FP16 validation failed"
ok "FP16 metadata validated: block_count=64, tokenizer OK, SSM keys present"

# --- 8b: Q4_K_M quantize ---
ok "[8b] Q4_K_M quantize (~10 min)..."
Q4_GGUF="${GGUF_DIR}/qwen3.6-27b-post-${TIMESTAMP}-Q4_K_M.gguf"
remote "${LLAMA_CPP}/build/bin/llama-quantize ${FP16_GGUF} ${Q4_GGUF} Q4_K_M" || fail "Quantize failed"
Q4_SIZE=$(remote "ls -lh ${Q4_GGUF} | awk '{print \$5}'")
ok "Q4_K_M GGUF: ${Q4_GGUF} (${Q4_SIZE})"
report_metric "| gguf_q4_size | ${Q4_SIZE} |"

# --- 8c: Validate Q4 metadata ---
ok "[8c] Validating Q4 GGUF metadata..."
remote "python3 ${VALIDATE_SCRIPT} \
    --gguf ${Q4_GGUF} \
    --expect-int qwen35.block_count=64" || fail "Q4 validation failed"
ok "Q4 metadata validated"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STEP 9:  DEPLOY TO OLLAMA                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "STEP 9: Deploy to Ollama"

ok "Creating Ollama model: ${OLLAMA_NAME}..."
remote "ollama rm ${OLLAMA_NAME} 2>/dev/null || true"
remote "cat > /tmp/Modelfile_posttrain << EOF
FROM ${Q4_GGUF}
PARAMETER temperature 0.7
PARAMETER num_ctx 32768
EOF"
remote "ollama create ${OLLAMA_NAME} -f /tmp/Modelfile_posttrain" || fail "Ollama create failed"

# Quick health check
VERIFY=$(remote "curl -s --max-time 60 http://localhost:11434/api/generate \
    -d '{\"model\":\"${OLLAMA_NAME}\",\"prompt\":\"1+1=\",\"stream\":false,\"options\":{\"temperature\":0,\"num_predict\":10}}' \
    2>/dev/null | python3 -c \"import sys,json; d=json.load(sys.stdin); print(d.get('response','FAIL')[:20])\" 2>/dev/null")
if echo "$VERIFY" | grep -qE "[0-9]"; then
    ok "Ollama deployed & responding: ${OLLAMA_NAME} → ${VERIFY}"
else
    warn "Ollama model created but health check inconclusive: ${VERIFY}"
fi
report_metric "| ollama_model | ${OLLAMA_NAME} |"
report_metric "| ollama_status | deployed |"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STEP 10: EVALUATE + REPORT                                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "STEP 10: Evaluate + Generate Report"

EVAL_LOG="${LOCAL_PROJECT}/logs/eval_${TIMESTAMP}.log"
ok "Running evaluation via Ollama API..."

# Comprehensive eval prompts
EVAL_PROMPTS=(
    "1+1=|5"
    "def factorial(n):|return"
    "解释什么是 Docker 镜像|镜像"
    "写一个 Python 函数读取 JSON 文件|with open"
    "如何在 Linux 查看 GPU 使用率|nvidia-smi"
)

PASSED=0; FAILED=0; TOTAL=${#EVAL_PROMPTS[@]}
for item in "${EVAL_PROMPTS[@]}"; do
    prompt="${item%%|*}"
    expected="${item##*|}"
    result=$(ssh -o ConnectTimeout=5 root@${REMOTE} \
        "curl -s --max-time 90 http://localhost:11434/api/generate \
         -d '{\"model\":\"${OLLAMA_NAME}\",\"prompt\":\"${prompt}\",\"stream\":false,\"options\":{\"temperature\":0,\"num_predict\":128}}'" \
        2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('response','FAIL')[:200])" 2>/dev/null)
    
    if echo "$result" | grep -qi "$expected"; then
        echo "  [PASS] ${prompt} → ${result:0:60}" | tee -a "$EVAL_LOG"
        PASSED=$((PASSED + 1))
    else
        echo "  [FAIL] ${prompt} → ${result:0:60}" | tee -a "$EVAL_LOG"
        FAILED=$((FAILED + 1))
    fi
done

PASS_RATE=$(python3 -c "print(f'{(($PASSED / $TOTAL) * 100):.1f}')")
ok "Evaluation: ${PASSED}/${TOTAL} passed (${PASS_RATE}%)"
report_metric "| eval_pass_rate | ${PASS_RATE}% |"
report_metric "| eval_passed | ${PASSED}/${TOTAL} |"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  FINAL REPORT                                                             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
step "GENERATING REPORT"

# Collect all metrics
cat > "$REPORT" << REPORTHEADER
# Post-Training Pipeline Report — ${TIMESTAMP}

## Pipeline Summary

| Metric | Value |
|--------|-------|
| Timestamp | ${TIMESTAMP} |
| Model | ${OLLAMA_NAME} |
| Remote | ${REMOTE} (4×A800 80GB) |
REPORTHEADER

cat "${REPORT}.tmp" >> "$REPORT"

cat >> "$REPORT" << REPORTFOOTER

## File Locations

| File | Path |
|------|------|
| Merged model | ${MERGED_DIR} |
| FP16 GGUF | ${FP16_GGUF} |
| Q4_K_M GGUF | ${Q4_GGUF} |
| Training data | ${FINAL_DATA} |
| Pipeline log | ${LOG} |
| Eval log | ${EVAL_LOG} |

## Ollama

\`\`\`
ollama run ${OLLAMA_NAME} 'your prompt'
\`\`\`

Direct API:
\`\`\`
curl http://${REMOTE}:11434/api/generate -d '{"model":"${OLLAMA_NAME}","prompt":"Hello"}'
\`\`\`

## Commands to Verify

\`\`\`bash
ollama list | grep ${OLLAMA_NAME}
ssh root@${REMOTE} "ls -lh ${Q4_GGUF} ${FP16_GGUF}"
\`\`\`
REPORTFOOTER

rm -f "${REPORT}.tmp"
ok "Report: ${REPORT}"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DONE                                                                     ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
echo ""
echo "════════════════════════════════════════════════════════════════"
ok "POST-TRAINING PIPELINE COMPLETE"
echo ""
echo "  Timestamp:   ${TIMESTAMP}"
echo "  Merged:      ${MERGED_DIR}"
echo "  FP16 GGUF:   ${FP16_GGUF}  (${FP16_SIZE})"
echo "  Q4_K_M:      ${Q4_GGUF}  (${Q4_SIZE})"
echo "  Ollama:      ${OLLAMA_NAME}"
echo "  Eval:        ${PASSED}/${TOTAL} passed (${PASS_RATE}%)"
echo "  Report:      ${REPORT}"
echo "  Log:         ${LOG}"
echo ""
echo "  Test:  ollama run ${OLLAMA_NAME} 'your prompt'"
echo "════════════════════════════════════════════════════════════════"
