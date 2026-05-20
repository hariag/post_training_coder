#!/usr/bin/env python3
"""Quality + diversity curation for instruction-tuning datasets.

Motivation (mapped from literature):
- Dedup and near-duplicate filtering improves LM quality and lowers memorization risk.
- Quality-only selection can collapse diversity; MMR helps balance quality and coverage.

Usage:
  python3 scripts/curate_quality_diversity.py \
    --input output/scored_now.jsonl \
    --output output/curated_train.jsonl \
    --augment-seeds output/augment_seeds.jsonl \
    --target-size 12000 --seed-size 1500
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--augment-seeds", required=True)
    p.add_argument("--target-size", type=int, default=12000)
    p.add_argument("--seed-size", type=int, default=1500)
    p.add_argument("--lambda-quality", type=float, default=0.75, help="MMR lambda")
    p.add_argument("--min-quality", type=float, default=3.3)
    p.add_argument("--max-per-bucket", type=int, default=800)
    return p.parse_args()


def norm_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def role_pairs(messages: list[dict]) -> list[tuple[str, str]]:
    pairs = []
    for i in range(1, len(messages)):
        if messages[i - 1].get("role") == "user" and messages[i].get("role") == "assistant":
            u = norm_text(messages[i - 1].get("content", ""))
            a = norm_text(messages[i].get("content", ""))
            if u and a:
                pairs.append((u, a))
    return pairs


def token_set(text: str) -> set[str]:
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}|[\u4e00-\u9fff]{2,}", text.lower())
    return set(toks)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def extract_signals(entry: dict) -> dict:
    msgs = entry.get("messages", [])
    pairs = role_pairs(msgs)
    total_chars = sum(len(norm_text(m.get("content", ""))) for m in msgs)
    code_hits = sum(1 for _, a in pairs if "```" in a or re.search(r"\bdef\s+\w+\(|\bclass\s+\w+", a))
    q = float(entry.get("quality", {}).get("avg_score", 0.0))
    if q <= 0:
        # fallback heuristic if unscored
        q = 2.8 + min(1.5, 0.4 * code_hits) + min(0.7, math.log10(max(total_chars, 20)) - 1.0)
    q = max(0.0, min(5.0, q))

    # Short/empty style penalty
    if len(pairs) == 0:
        q -= 0.8
    if total_chars < 200:
        q -= 0.4

    # Tool dump penalty
    dump_pen = 0.0
    for m in msgs:
        c = m.get("content", "")
        if len(c) > 1800:
            lines = c.splitlines()
            if len(lines) > 20:
                ts_lines = sum(1 for l in lines if re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}", l))
                if ts_lines / max(len(lines), 1) > 0.25:
                    dump_pen += 0.5
    q = max(0.0, q - dump_pen)

    first_user = pairs[0][0] if pairs else ""
    sig = token_set(first_user)
    if not sig:
        sig = token_set(" ".join(norm_text(m.get("content", ""))[:200] for m in msgs[:2]))

    meta = entry.get("metadata", {})
    bucket = f"{meta.get('user','unknown')}|{meta.get('tool','unknown')}"
    uniq_key = hashlib.md5(
        json.dumps(
            [{"r": m.get("role"), "c": norm_text(m.get("content", ""))[:500]} for m in msgs],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "quality": q,
        "pairs": len(pairs),
        "sig": sig,
        "bucket": bucket,
        "uniq_key": uniq_key,
        "code_hits": code_hits,
    }


def dedup_entries(entries: list[dict], feats: list[dict]) -> tuple[list[dict], list[dict]]:
    seen = set()
    out_e, out_f = [], []
    for e, f in zip(entries, feats):
        k = f["uniq_key"]
        if k in seen:
            continue
        seen.add(k)
        out_e.append(e)
        out_f.append(f)
    return out_e, out_f


def mmr_select(entries: list[dict], feats: list[dict], k: int, lam: float, max_per_bucket: int) -> list[int]:
    candidates = [i for i, f in enumerate(feats) if f["quality"] >= 0.0]
    candidates.sort(key=lambda i: feats[i]["quality"], reverse=True)

    selected = []
    bucket_count = defaultdict(int)

    while candidates and len(selected) < k:
        best_i = None
        best_score = -1e9
        for i in candidates[:2500]:  # cap per-iteration compute
            b = feats[i]["bucket"]
            if bucket_count[b] >= max_per_bucket:
                continue
            q = feats[i]["quality"] / 5.0
            if not selected:
                score = q
            else:
                max_sim = 0.0
                s_i = feats[i]["sig"]
                for j in selected[-300:]:
                    sim = jaccard(s_i, feats[j]["sig"])
                    if sim > max_sim:
                        max_sim = sim
                score = lam * q - (1 - lam) * max_sim
            if score > best_score:
                best_score = score
                best_i = i

        if best_i is None:
            break

        selected.append(best_i)
        bucket_count[feats[best_i]["bucket"]] += 1
        candidates.remove(best_i)

    return selected


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)
    seed_path = Path(args.augment_seeds)

    entries = []
    with in_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))

    feats = [extract_signals(e) for e in entries]

    # Hard minimum quality gate.
    gated = [(e, ft) for e, ft in zip(entries, feats) if ft["quality"] >= args.min_quality]
    if not gated:
        raise RuntimeError("No entries survived min-quality gate; lower --min-quality")

    entries2 = [x[0] for x in gated]
    feats2 = [x[1] for x in gated]
    entries2, feats2 = dedup_entries(entries2, feats2)

    keep_idx = mmr_select(entries2, feats2, args.target_size, args.lambda_quality, args.max_per_bucket)
    curated = [entries2[i] for i in keep_idx]

    # Seeds: highest quality among curated, with stronger diversity.
    seed_idx = mmr_select(curated, [extract_signals(e) for e in curated], args.seed_size, 0.65, 200)
    seeds = [curated[i] for i in seed_idx]

    write_jsonl(out_path, curated)
    write_jsonl(seed_path, seeds)

    print(f"Input: {len(entries)}")
    print(f"After gate+dedup: {len(entries2)}")
    print(f"Curated: {len(curated)} -> {out_path}")
    print(f"Augment seeds: {len(seeds)} -> {seed_path}")


if __name__ == "__main__":
    main()
