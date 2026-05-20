#!/usr/bin/env python3
"""Data augmentation pipeline using deepseek-v4-pro."""
import argparse, hashlib, json, os, re, subprocess, time
from pathlib import Path
from datetime import datetime

OUT = Path("/root/post_training_coder/data/output")

DS_CONFIG = {
    "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    "api_key": os.environ.get("DEEPSEEK_API_KEY", "").strip(),
    "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro"),
}


def call_ds(messages: list, temperature: float = 0.7, max_tokens: int = 4096) -> str:
    if not DS_CONFIG["api_key"]:
        raise RuntimeError("DEEPSEEK_API_KEY is not set. Export it before running augmentation.")

    payload = {"model": DS_CONFIG["model"], "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature}
    r = subprocess.run([
        "curl", "-s", "--connect-timeout", "300",
        f"{DS_CONFIG['base_url']}/chat/completions",
        "-H", f"Authorization: Bearer {DS_CONFIG['api_key']}",
        "-H", "Content-Type: application/json",
        "-d", json.dumps(payload, ensure_ascii=False)
    ], capture_output=True, text=True, timeout=360)
    try:
        data = json.loads(r.stdout)
        if "choices" in data:
            return data["choices"][0]["message"]["content"]
    except:
        pass
    return None


def looks_useful_answer(text: str) -> bool:
    if not text or len(text.strip()) < 80:
        return False
    if "```" in text:
        return True
    hints = [r"\bdef\s+\w+\(", r"\bclass\s+\w+", r"\bSELECT\b.+\bFROM\b", r"\bfunction\s+\w+\s*\("]
    return any(re.search(p, text, re.IGNORECASE | re.DOTALL) for p in hints)


STRATEGIES = {
    "deepen": {
        "label": "深度化",
        "prompt": "将以下编程问题深度化——增加边界条件、性能约束、多语言支持等要求。只返回新问题：\n\n{question}\n\n深度化问题：",
        "temp": 0.7,
    },
    "broaden": {
        "label": "广度化",
        "prompt": "将以下编程问题广度化——扩展到相关技术栈或不同应用场景。只返回新问题：\n\n{question}\n\n广度化问题：",
        "temp": 0.8,
    },
    "concretize": {
        "label": "具体化",
        "prompt": "将以下编程问题具体化——添加错误信息、日志输出、具体文件路径等真实开发上下文。只返回新问题：\n\n{question}\n\n具体化问题：",
        "temp": 0.6,
    },
}

ANSWER_PROMPT = "你是一个专家级编程助手。简洁回答（重点给代码方案）：\n\n{question}"


def augment_one(entry: dict, strategy: str) -> dict:
    msgs = entry["messages"]
    first_user = next((m["content"] for m in msgs if m["role"] == "user"), None)
    if not first_user or len(first_user) < 30:
        return None

    cfg = STRATEGIES[strategy]
    
    # Step 1: Generate new question
    new_q = call_ds([{"role": "user", "content": cfg["prompt"].format(question=first_user[:2500])}],
                    temperature=min(cfg["temp"], 0.7), max_tokens=2048)
    if not new_q or len(new_q) < 20:
        return None
    if new_q.strip() == first_user.strip():
        return None
    
    # Step 2: Generate answer (shorter, faster)
    new_a = call_ds([{"role": "user", "content": ANSWER_PROMPT.format(question=new_q)}],
                    temperature=0.4, max_tokens=4096)
    if not looks_useful_answer(new_a):
        return None

    system_msg = msgs[0]["content"] if msgs[0]["role"] == "system" else "You are an expert coding assistant."
    return {
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": new_q.strip()},
            {"role": "assistant", "content": new_a.strip()},
        ],
        "metadata": {
            "source": f"augmented/{strategy}",
            "user": entry["metadata"]["user"],
            "machine": "augmented",
            "tool": f"augmented_{strategy}",
            "num_turns": 2,
            "aug_strategy": strategy,
            "original_score": entry.get("quality", {}).get("avg_score", 0),
            "generated_at": datetime.now().isoformat(),
        }
    }


def find_latest_scored_file(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(p)
    candidates = sorted(OUT.glob("scored_*.jsonl"), reverse=True)
    if candidates:
        return candidates[0]
    fallback = OUT / "scored_dataset.jsonl"
    return fallback


def main():
    parser = argparse.ArgumentParser(description="Standalone augmentation pipeline")
    parser.add_argument("--input", default="", help="Input scored jsonl. Defaults to latest output/scored_*.jsonl")
    parser.add_argument("--min-score", type=float, default=4.3)
    parser.add_argument("--max-candidates", type=int, default=30)
    args = parser.parse_args()

    scored_file = find_latest_scored_file(args.input)
    if not scored_file.exists():
        print(f"ERROR: {scored_file} not found")
        return

    with open(scored_file) as f:
        entries = [json.loads(l) for l in f]

    high_q = [e for e in entries if e.get("quality", {}).get("avg_score", 0) >= args.min_score]
    print(f"High-quality (score>={args.min_score}): {len(high_q)}/{len(entries)}")

    # Pick diverse candidates
    seen, candidates = set(), []
    for e in sorted(high_q, key=lambda e: e["quality"]["avg_score"], reverse=True):
        key = f"{e['metadata']['user']}_{e['metadata']['tool']}"
        if key not in seen or len(candidates) < 10:
            candidates.append(e)
            seen.add(key)

    candidates = candidates[:args.max_candidates]
    print(f"Augmenting {len(candidates)} sources x 3 strategies = {len(candidates)*3} max")

    augmented = []
    seen = set()
    for i, entry in enumerate(candidates):
        for strategy in STRATEGIES:
            result = augment_one(entry, strategy)
            if result:
                digest = hashlib.md5(
                    json.dumps(result["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()
                if digest not in seen:
                    seen.add(digest)
                    augmented.append(result)
            print(f"  [{i+1}/{len(candidates)}] {strategy}: {'OK' if result else 'FAIL'}")
            time.sleep(0.5)

    all_entries = entries + augmented
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUT / f"augmented_dataset_{ts}.jsonl"
    with open(output_file, "w") as f:
        for e in all_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"\nSaved: {output_file}")
    print(f"Total: {len(all_entries)} (original: {len(entries)}, augmented: {len(augmented)})")


if __name__ == "__main__":
    main()
