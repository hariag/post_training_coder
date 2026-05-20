#!/usr/bin/env python3
"""Best-of-n synthetic augmentation with judge-based acceptance.

Pipeline:
1) Read high-quality seed samples.
2) Generate multiple instruction variants (Evol-Instruct style).
3) Generate multiple answers per variant.
4) Judge candidates on correctness/helpfulness/code_quality/completeness.
5) Keep only accepted top candidates.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path("/root/post_training_coder")
OUT = PROJECT / "data/output"

LOCAL_LLM = {
    "base_url": os.environ.get("LOCAL_LLM_BASE_URL", "http://10.10.0.180:8000/v1"),
    "api_key": os.environ.get("LOCAL_LLM_API_KEY", "NOT_NEEDED"),
    "model": os.environ.get("LOCAL_LLM_MODEL", "qwen3.6-27b"),
    "max_tokens": 2048,
}

TEACHER = {
    "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    "api_key": os.environ.get("DEEPSEEK_API_KEY", "").strip(),
    "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro"),
    "max_tokens": 4096,
}

STRATEGIES = {
    "deepen": "将问题深度化：增加边界条件、性能约束、错误恢复要求。只返回新问题。\n\n原问题:\n{q}",
    "broaden": "将问题广度化：扩展到相邻技术栈或部署场景。只返回新问题。\n\n原问题:\n{q}",
    "concretize": "将问题具体化：加入真实日志、文件路径、版本约束。只返回新问题。\n\n原问题:\n{q}",
    "test_first": "把问题改写成“先写测试再实现”的形式。只返回新问题。\n\n原问题:\n{q}",
}

ANSWER_PROMPT = "你是资深编程助手。请给出可执行、可验证的解决方案，优先给代码与关键解释。\n\n问题:\n{q}"

JUDGE_PROMPT = """你是数据质检员。对下面问答评分并给结论。
只返回 JSON：
{"correctness":1-5,"helpfulness":1-5,"code_quality":1-5,"completeness":1-5,"accept":true/false,"reason":"<=30字"}

问题:
{q}

回答:
{a}
"""


def call_llm(cfg: dict, messages: list, temperature: float = 0.2, timeout: int = 120) -> str | None:
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "max_tokens": cfg["max_tokens"],
        "temperature": temperature,
    }
    headers = ["-H", "Content-Type: application/json"]
    key = cfg.get("api_key", "")
    if key and key != "NOT_NEEDED":
        headers.extend(["-H", f"Authorization: Bearer {key}"])

    try:
        r = subprocess.run(
            [
                "curl", "-s", "--connect-timeout", str(timeout),
                f"{cfg['base_url']}/chat/completions",
                *headers,
                "-d", json.dumps(payload, ensure_ascii=False),
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 60,
        )
        data = json.loads(r.stdout)
        if "choices" not in data:
            return None
        return data["choices"][0]["message"].get("content", "")
    except Exception:
        return None


def parse_judge(text: str) -> dict | None:
    if not text:
        return None
    cands = []
    t = text.strip()
    if t.startswith("{") and t.endswith("}"):
        cands.append(t)
    cands.extend(re.findall(r"\{[\s\S]*?\}", t))
    for x in cands:
        try:
            d = json.loads(x)
        except Exception:
            continue
        keys = ["correctness", "helpfulness", "code_quality", "completeness", "accept"]
        if not all(k in d for k in keys):
            continue
        try:
            vals = [int(d[k]) for k in keys[:-1]]
            if not all(1 <= v <= 5 for v in vals):
                continue
        except Exception:
            continue
        d["avg"] = round(sum(vals) / 4, 2)
        d["accept"] = bool(d["accept"])
        return d
    return None


def extract_seed_question(entry: dict) -> str | None:
    for m in entry.get("messages", []):
        if m.get("role") == "user" and len(m.get("content", "")) >= 20:
            return m["content"].strip()
    return None


def best_answer_for_question(question: str, ans_n: int, min_avg: float):
    cands = []
    for _ in range(ans_n):
        a = call_llm(TEACHER, [{"role": "user", "content": ANSWER_PROMPT.format(q=question)}], temperature=0.4, timeout=180)
        if not a or len(a.strip()) < 60:
            continue
        j = call_llm(LOCAL_LLM, [{"role": "user", "content": JUDGE_PROMPT.format(q=question[:2000], a=a[:3500])}], temperature=0.0, timeout=120)
        jd = parse_judge(j or "")
        if not jd:
            continue
        cands.append((jd["avg"], jd["accept"], jd, a.strip()))

    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best = cands[0]
    if (best[0] < min_avg) or (not best[1]):
        return None
    return {"answer": best[3], "judge": best[2]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True, help="JSONL seeds from curate_quality_diversity.py")
    p.add_argument("--output", default="", help="Output JSONL path")
    p.add_argument("--max-seeds", type=int, default=300)
    p.add_argument("--q-n", type=int, default=2, help="questions per strategy")
    p.add_argument("--a-n", type=int, default=2, help="answers per question")
    p.add_argument("--min-judge-avg", type=float, default=4.0)
    p.add_argument("--sleep", type=float, default=0.3)
    args = p.parse_args()

    if not TEACHER["api_key"]:
        raise RuntimeError("DEEPSEEK_API_KEY is required for synthetic augmentation")

    seeds = []
    with Path(args.seeds).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                seeds.append(json.loads(line))
    random.shuffle(seeds)
    seeds = seeds[: args.max_seeds]

    out = Path(args.output) if args.output else OUT / f"augmented_bon_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    seen_q = set()
    produced = []

    for i, seed in enumerate(seeds, start=1):
        q0 = extract_seed_question(seed)
        if not q0:
            continue

        system_msg = "You are an expert coding assistant."
        if seed.get("messages") and seed["messages"][0].get("role") == "system":
            system_msg = seed["messages"][0].get("content", system_msg)

        for st, tmpl in STRATEGIES.items():
            for _ in range(args.q_n):
                new_q = call_llm(TEACHER, [{"role": "user", "content": tmpl.format(q=q0[:2200])}], temperature=0.7, timeout=120)
                if not new_q:
                    continue
                new_q = new_q.strip()
                if len(new_q) < 25 or new_q == q0 or new_q in seen_q:
                    continue

                best = best_answer_for_question(new_q, args.a_n, args.min_judge_avg)
                if not best:
                    continue

                seen_q.add(new_q)
                produced.append({
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": new_q},
                        {"role": "assistant", "content": best["answer"]},
                    ],
                    "metadata": {
                        "source": f"augmented/{st}",
                        "tool": "augmented_bon",
                        "num_turns": 2,
                        "parent_source": seed.get("metadata", {}).get("source", ""),
                        "judge": best["judge"],
                        "generated_at": datetime.now().isoformat(),
                    },
                })
                time.sleep(args.sleep)

        if i % 20 == 0:
            print(f"processed seeds: {i}/{len(seeds)} generated={len(produced)}", flush=True)

    with out.open("w", encoding="utf-8") as f:
        for x in produced:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print(f"Seeds: {len(seeds)}")
    print(f"Generated accepted samples: {len(produced)}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
