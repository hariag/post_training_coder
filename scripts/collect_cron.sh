#!/bin/bash
# Cron collection script: pull new sessions from all machines and rebuild dataset
# Runs daily via cron. Only pulls data newer than 1 day.

set -e
PROJECT=/root/post_training_coder
LOG=$PROJECT/logs/collect_$(date +%Y%m%d_%H%M%S).log
mkdir -p $PROJECT/logs

exec > >(tee -a $LOG) 2>&1

echo "=== Collection started at $(date) ==="

# Rsync from all machines (only newer files)
declare -A PULLS
PULLS["172.16.20.215_root_claude"]="root@172.16.20.215:/root/.claude/projects/"
PULLS["172.16.20.215_haria_claude"]="root@172.16.20.215:/home/haria/.claude/projects/"
PULLS["172.16.20.215_haria_codex"]="root@172.16.20.215:/home/haria/.codex/sessions/"
PULLS["172.16.20.215_haria_gemini"]="root@172.16.20.215:/home/haria/.gemini/tmp/"
PULLS["172.16.20.215_root_hermes"]="root@172.16.20.215:/root/.hermes/sessions/"
PULLS["10.10.0.180_root_claude"]="root@10.10.0.180:/root/.claude/projects/"
PULLS["10.10.0.180_root_hermes"]="root@10.10.0.180:/root/.hermes/sessions/"
PULLS["103.79.79.241_root_claude"]="root@103.79.79.241:/root/.claude/projects/"
PULLS["103.79.79.241_root_hermes"]="root@103.79.79.241:/root/.hermes/sessions/"
PULLS["103.79.79.241_haria_claude"]="root@103.79.79.241:/home/haria/.claude/projects/"
PULLS["103.79.79.241_haria_hermes"]="root@103.79.79.241:/home/haria/.hermes/sessions/"
PULLS["localhost_root_claude"]="/root/.claude/projects/"
PULLS["localhost_root_hermes"]="/root/.hermes/sessions/"

for dest_dir in "${!PULLS[@]}"; do
    src="${PULLS[$dest_dir]}"
    dest="$PROJECT/data/raw/$dest_dir"
    mkdir -p "$dest"
    
    if [[ "$src" == /* ]]; then
        # Local path
        rsync -avz --ignore-existing "$src" "$dest/" 2>&1 | tail -1
    else
        # Remote path
        rsync -avz --ignore-existing --timeout=10 \
            -e "ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no" \
            "$src" "$dest/" 2>&1 | tail -1
    fi
done

echo "=== Pull complete, running parser ==="

cd $PROJECT
python3 pipeline/pipeline_v2.py

echo "=== Collection complete at $(date) ==="
echo "Output: $PROJECT/data/output/posttraining_coder_dataset.jsonl"
