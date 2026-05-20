# Repository Guidelines

## Project Structure & Module Organization
This repository builds and evaluates a post-training dataset and model workflow for Qwen 3.6.

- Core pipelines: `pipeline/pipeline_v2.py` (session parsing), `pipeline/preprocess.py` (redaction/cleanup), `pipeline/quality_pipeline.py` (scoring/rewrite/augment stages), `pipeline/augment_pipeline.py` (standalone augmentation).
- Data directories: `data/raw/` (collected sessions), `data/output/` (intermediate/final JSONL), `data/augmented/` and `data/mixed/` (augmentation and mixed splits), `logs/` (run artifacts).
- Shell scripts: `scripts/posttrain.sh` (end-to-end orchestration), `scripts/collect_cron.sh` (cron collection), `scripts/train_pipeline.sh` (training).
- Utilities: `scripts/` (`augment_generate.py`, `augment_validate.py`, `augment_best_of_n.py`, `curate_quality_diversity.py`, `dedup_cluster.py`, `mix_dataset.py`, `build_final2.py`, `validate_gguf.py`, `patch_qwen35_block_count.py`).
- Test scripts: `scripts/test/` (`test_f16.sh`, `test_q4.sh`, `test_multiturn_f16.sh`, `test_multiturn_q4.sh`).
- Config: `config/` (`Modelfile_q4` Ollama model definition).
- Skills: `skills/unsloth-qwen36-27b-gguf-skill/` (reusable skill bundle).

## Build, Test, and Development Commands
- `python3 pipeline/pipeline_v2.py`: parse `data/raw/` into `data/output/posttraining_coder_dataset.jsonl`.
- `python3 pipeline/preprocess.py`: redact secrets, remove low-quality entries, deduplicate.
- `python3 pipeline/quality_pipeline.py --stage score --input <in.jsonl> --output <out.jsonl>`: quality scoring.
- `bash scripts/collect_cron.sh`: pull new session data via `rsync` and rebuild dataset.
- `bash scripts/posttrain.sh --dry-run`: validate pipeline steps without executing training.
- `bash scripts/test/test_f16.sh`, `bash scripts/test/test_q4.sh`, `bash scripts/test/test_multiturn_f16.sh`, `bash scripts/test/test_multiturn_q4.sh`: llama.cpp/Ollama smoke tests.

## Coding Style & Naming Conventions
- Python: 4-space indentation, `snake_case` for functions/variables, `UPPER_SNAKE_CASE` for constants, concise module docstrings.
- Bash: keep scripts executable, prefer `set -e`, use uppercase env-style config vars (for example `WORK_DIR`, `MODEL_DIR`).
- File naming: pipeline scripts use descriptive suffixes (`*_pipeline.py`, `*_validate.py`, `test_*.sh`).
- No enforced formatter/linter config exists at repo root; preserve existing style and keep diffs minimal.

## Testing Guidelines
- Primary checks are workflow and inference smoke tests, not unit-test suites.
- Run at least one data-path check (`pipeline_v2.py` + `preprocess.py`) and one model-path check (`test_q4.sh` or `test_f16.sh`) for relevant changes.
- For data-mix or augmentation changes, validate outputs with `python3 scripts/augment_validate.py --help` and `python3 scripts/dedup_cluster.py --help` before full runs.

## Commit & Pull Request Guidelines
- Current branch has no commit history yet; adopt imperative, scoped commit messages (for example: `pipeline: tighten secret redaction regex`).
- Keep commits focused (pipeline logic, data tooling, or test scripts separately).
- PRs should include: purpose, changed scripts/files, commands run, and key output locations (for example `output/`, `logs/`, `reports/`).
- For model/eval changes, include before/after metrics or sample command outputs.

## Security & Configuration Tips
- Never commit raw credentials or private session dumps.
- Keep secret redaction patterns in `pipeline/pipeline_v2.py` and `pipeline/preprocess.py` aligned when adding new providers/tokens.
- Many scripts assume fixed absolute paths (for example `/root/post_training_coder/data/output`, `/data16t/llama.cpp`); update carefully and document path changes in PRs.
