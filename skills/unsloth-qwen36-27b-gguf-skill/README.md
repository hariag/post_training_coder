# unsloth-qwen36-27b-gguf skill

This bundle contains a Codex/ChatGPT-style skill for the Qwen3.6-27B post-training pipeline:

Unsloth LoRA SFT → merge HF safetensors → FP16 GGUF → validate/alignment-check → Q4_K_M GGUF → validate/alignment-check → Ollama smoke test.

It now includes:
- profile-based training modes (`accuracy`, `balanced`, `speed`) in `scripts/train_lora.py`
- quality-score gating (`--min-quality-score`) for higher training signal quality
- stage/timing-aware conversion + quantization in `scripts/convert_and_quantize.sh`

## Contents

- `SKILL.md` — skill manifest and operating instructions.
- `scripts/` — reusable command-line helpers.
- `references/runbook.md` — operator-facing command sequence.
- `references/eval_prompts.jsonl` — minimal smoke/alignment prompt set.

## Install

Copy this directory into a skills search path used by your agent, for example a repo-local `.agents/skills/` directory.

```bash
mkdir -p .agents/skills
cp -r unsloth-qwen36-27b-gguf-skill .agents/skills/unsloth-qwen36-27b-gguf
```

Then invoke the skill explicitly by name, or ask for the Qwen3.6-27B Unsloth GGUF pipeline.
