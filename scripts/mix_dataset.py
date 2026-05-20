#!/usr/bin/env python3
"""
mix_dataset.py — 数据混合、配比、切分
按 parent_id 分组切分 train/val/test，混合原始+增广

Usage:
  python3 scripts/mix_dataset.py \
    --original output/scored_now.jsonl \
    --augmented augmented/v1/deduped.jsonl \
    --output-dir mixed \
    --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \
    --group-by parent_id
"""

import json, os, random, argparse
from collections import defaultdict

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True)
    parser.add_argument("--augmented", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load
    original = []
    with open(args.original) as f:
        for l in f:
            if l.strip():
                d = json.loads(l)
                d["_source"] = "original"
                original.append(d)
    
    augmented = []
    with open(args.augmented) as f:
        for l in f:
            if l.strip():
                d = json.loads(l)
                d["_source"] = "augmented"
                augmented.append(d)
    
    print(f"Original: {len(original)}, Augmented: {len(augmented)}")
    
    # If no augmented data, just split original
    if len(augmented) == 0:
        all_samples = original
    else:
        target_total = min(len(original) + len(augmented), 600)
        orig_count = int(target_total * 0.35)
        if len(original) > orig_count:
            random.shuffle(original)
            original = original[:orig_count]
        aug_count = target_total - len(original)
        if len(augmented) > aug_count:
            random.shuffle(augmented)
            augmented = augmented[:aug_count]
        all_samples = original + augmented
    
    print(f"Mixed: {len(original)} original + {len(augmented)} augmented = {len(all_samples)}")
    
    # Group by parent_id for split
    groups = defaultdict(list)
    for s in all_samples:
        pid = s.get("parent_id", s.get("id", "unknown"))
        groups[pid].append(s)
    
    # Split groups
    group_ids = list(groups.keys())
    random.shuffle(group_ids)
    
    n = len(group_ids)
    train_end = int(n * args.train_ratio)
    val_end = int(n * (args.train_ratio + args.val_ratio))
    
    train_ids = set(group_ids[:train_end])
    val_ids = set(group_ids[train_end:val_end])
    test_ids = set(group_ids[val_end:])
    
    train = [s for gid in train_ids for s in groups[gid]]
    val = [s for gid in val_ids for s in groups[gid]]
    test = [s for gid in test_ids for s in groups[gid]]
    
    # Write
    for name, data in [("train_sft_v1", train), ("val_sft_v1", val), ("test_sft_v1", test)]:
        outfile = os.path.join(args.output_dir, f"{name}.jsonl")
        with open(outfile, "w") as f:
            for d in data:
                # Remove internal fields
                d.pop("_source", None)
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"{name}: {len(data)} → {outfile}")
    
    # Manifest
    manifest = {
        "version": "v1",
        "original": len(original),
        "augmented": len(augmented),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "ratios": {"original": 0.35, "augmented": 0.65},
        "split_ratios": {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        "group_by": "parent_id",
        "seed": args.seed,
    }
    with open(os.path.join(args.output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest: {os.path.join(args.output_dir, 'manifest.json')}")

if __name__ == "__main__":
    main()
