#!/usr/bin/env bash
set -euo pipefail

PROJECT=/root/post_training_coder
OUT=$PROJECT/data/output

SCORED_IN=${1:-$OUT/scored_now.jsonl}
CURATED_OUT=${2:-$OUT/curated_train.jsonl}
SEEDS_OUT=${3:-$OUT/augment_seeds.jsonl}
AUG_OUT=${4:-$OUT/augmented_bon_now.jsonl}

cd "$PROJECT"

python3 scripts/curate_quality_diversity.py \
  --input "$SCORED_IN" \
  --output "$CURATED_OUT" \
  --augment-seeds "$SEEDS_OUT" \
  --target-size 12000 \
  --seed-size 1500

python3 scripts/augment_best_of_n.py \
  --seeds "$SEEDS_OUT" \
  --output "$AUG_OUT" \
  --max-seeds 300 \
  --q-n 2 \
  --a-n 2 \
  --min-judge-avg 4.0

echo "Curated: $CURATED_OUT"
echo "Seeds:   $SEEDS_OUT"
echo "Aug:     $AUG_OUT"
