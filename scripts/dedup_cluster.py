#!/usr/bin/env python3
"""
dedup_cluster.py — 去重与聚类
1. 精确去重 (messages hash)
2. N-gram 近重复检测
3. 按任务类型聚类，控制每类比例

Usage:
  python3 scripts/dedup_cluster.py \
    --input augmented/v1/accepted.jsonl \
    --output augmented/v1/deduped.jsonl \
    --sim-threshold 0.90
"""

import json, hashlib, re, argparse
from collections import Counter, defaultdict

def normalize(text: str) -> str:
    """规范化文本用于去重"""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', 'IP_ADDR', text)
    text = re.sub(r'/home/\w+/', '/home/USER/', text)
    text = re.sub(r'/root/', '/root/', text)  # keep
    return text.strip()

def messages_hash(messages: list) -> str:
    """精确 hash"""
    text = normalize(json.dumps(messages, sort_keys=True, ensure_ascii=False))
    return hashlib.sha256(text.encode()).hexdigest()

def ngram_sim(text1: str, text2: str, n: int = 3) -> float:
    """N-gram Jaccard similarity"""
    def ngrams(t, n):
        return set(t[i:i+n] for i in range(len(t)-n+1))
    ng1 = ngrams(text1, n)
    ng2 = ngrams(text2, n)
    if not ng1 or not ng2:
        return 0.0
    return len(ng1 & ng2) / len(ng1 | ng2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sim-threshold", type=float, default=0.90)
    parser.add_argument("--max-per-tag", type=int, default=50, help="Max samples per task tag")
    args = parser.parse_args()
    
    with open(args.input) as f:
        samples = [json.loads(l) for l in f if l.strip()]
    
    print(f"Input: {len(samples)} samples")
    
    # 1. Exact dedup
    seen = set()
    deduped = []
    for s in samples:
        h = messages_hash(s.get("messages", []))
        if h not in seen:
            seen.add(h)
            deduped.append(s)
    print(f"After exact dedup: {len(deduped)} (removed {len(samples) - len(deduped)})")
    
    # 2. N-gram near-duplicate
    texts = [normalize(json.dumps(s.get("messages", []), ensure_ascii=False)) for s in deduped]
    kept = []
    dropped = 0
    for i, s in enumerate(deduped):
        dup = False
        for j in range(i):
            if i != j and ngram_sim(texts[i], texts[j]) > args.sim_threshold:
                dup = True
                dropped += 1
                break
        if not dup:
            kept.append(s)
        if i % 20 == 0:
            pass  # progress
    
    print(f"After N-gram dedup: {len(kept)} (removed {dropped})")
    
    # 3. Tag-based clustering
    tag_counts = Counter()
    for s in kept:
        tags = s.get("tags", ["general"])
        for t in tags:
            tag_counts[t] += 1
    
    print("Tag distribution:")
    for tag, count in tag_counts.most_common():
        print(f"  {tag}: {count}")
    
    # Cap per tag
    tag_counters = defaultdict(int)
    final = []
    for s in kept:
        tags = s.get("tags", ["general"])
        exceeded = all(tag_counters[t] >= args.max_per_tag for t in tags)
        if not exceeded:
            final.append(s)
            for t in tags:
                tag_counters[t] += 1
    
    print(f"After tag capping: {len(final)} (max {args.max_per_tag}/tag)")
    
    with open(args.output, "w") as f:
        for s in final:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    
    print(f"Output: {args.output} ({len(final)} entries)")

if __name__ == "__main__":
    main()
