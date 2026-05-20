#!/bin/bash
# Qwen3.6-27B training — follows official Unsloth notebook pattern
set -e
WORKDIR=/data16t/haria/post_training
cd $WORKDIR
LOG=$WORKDIR/train_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a $LOG) 2>&1

echo "=== Unsloth Training (notebook pattern) ==="
echo "Started: $(date)"

source /root/anaconda3/bin/activate unsloth_train
export HF_HUB_OFFLINE=1
export HF_ENDPOINT=https://hf-mirror.com

# Stop SGLang
OLD_PID=$(pgrep -f "sglang serve" | head -1)
[ -n "$OLD_PID" ] && kill -15 $OLD_PID && sleep 8 && kill -9 $OLD_PID 2>/dev/null
sleep 3
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# Restore model_type if previously patched
python3 -c "
import json
p='/data16t/Qwen3.6-27B/config.json'
with open(p) as f: c=json.load(f)
if c.get('model_type')=='qwen3': c['model_type']='qwen3_5'; json.dump(c,open(p,'w'),indent=2)
print('model_type: '+c['model_type'])
"

# Dataset
python3 << 'PY'
import json
from datasets import Dataset
with open("data/final_v2.jsonl") as f:
    data = [json.loads(l) for l in f]
usable = [d for d in data if d.get("quality",{}).get("avg_score",0)>=3.0]
train_data = []
for e in usable:
    text = ""
    for m in e["messages"]:
        r,c = m["role"],m["content"]
        if r=="system": text+=f"<|im_start|>system\n{c}<|im_end|>\n"
        elif r=="user": text+=f"<|im_start|>user\n{c}<|im_end|>\n"
        elif r=="assistant": text+=f"<|im_start|>assistant\n{c}<|im_end|>\n"
    train_data.append({"text":text})
Dataset.from_list(train_data).save_to_disk("data/train_dataset")
print(f"Saved {len(train_data)} samples")
PY

# Training — following official notebook
echo ""
echo "=== Training ==="
python3 << 'PY'
import torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from datasets import load_from_disk
from trl import SFTTrainer, SFTConfig

dataset = load_from_disk("data/train_dataset")
print(f"Samples: {len(dataset)}")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/data16t/Qwen3.6-27B",
    max_seq_length=8192,
    load_in_4bit=True,
    local_files_only=True,
    use_exact_model_name=True,
    fast_inference=False,
    max_lora_rank=64,
    gpu_memory_utilization=0.85,
)
print(f"Loaded. GPU: {torch.cuda.memory_allocated()/1e9:.1f}GB")

tokenizer = get_chat_template(tokenizer, chat_template="chatml",
    mapping={"role":"role","content":"content","user":"user","assistant":"assistant"})

model = FastLanguageModel.get_peft_model(model,
    r=64, lora_alpha=32, lora_dropout=0,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407, bias="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=3,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        seed=3407,
        push_to_hub=False,
        report_to="none",
        logging_dir="./logs",
        logging_strategy="steps",
        logging_first_step=True,
    ),
)

print("Training...")
trainer.train()
trainer.save_model("./model_final")
tokenizer.save_pretrained("./model_final")
print("Done ✓")
PY

# Export
echo ""
echo "=== Export ==="
python3 << 'PY'
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./model_final", max_seq_length=8192, load_in_4bit=True,
)
model.save_pretrained_gguf("./export/gguf", tokenizer, quantization_method="q4_k_m")
model.save_pretrained_merged("./export/vllm", tokenizer, save_method="merged_16bit")
print("Exported ✓")
PY

# Restart SGLang
echo ""
echo "=== Restart SGLang ==="
bash /home/fante/restart_sglang_35b_optimized.sh

echo "DONE — $(date)"
