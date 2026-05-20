#!/usr/bin/env python3
"""
augment_generate.py — 增广数据生成器
输入: final_v2.jsonl 或 scored 高质量样本
输出: 多种增广候选样本

策略:
  1. 问法改写 (rewrite)       — 2~3 条/种子
  2. 上下文变体 (context)     — 1~2 条/种子
  3. 多轮对话 (multi_turn)   — 1~2 条/种子
  4. 错误修复 (error_fix)     — 1~2 条/种子
  5. 代码审查 (code_review)   — 1~2 条/种子
  6. 偏好对 (preference)      — 1 对/种子

Usage:
  python3 scripts/augment_generate.py \
    --input output/scored_now.jsonl \
    --output-dir augmented/v1 \
    --teacher deepseek-v4-pro \
    --max-seeds 50
"""

import json, os, re, time, random, subprocess, argparse
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

# ─── Config ──────────────────────────────────────────────────────────────────
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")

TEACHER = {
    "base_url": DEEPSEEK_BASE_URL,
    "api_key": DEEPSEEK_API_KEY,
    "model": DEEPSEEK_MODEL,
    "max_tokens": 4096,
}

TAG_MAP = {
    "docker":    ["docker", "build", "image", "container", "compose", "Dockerfile"],
    "cuda":      ["cuda", "nvcc", "cudnn", "nvidia-smi", "nvidia", "gpu", "driver"],
    "deploy":    ["deploy", "部署", "serve", "server", "端口", "port", "vllm", "sglang", "ollama", "litellm"],
    "debug":     ["error", "报错", "traceback", "exception", "failed", "失败", "debug", "排查"],
    "code_review": ["review", "审查", "PR", "diff", "commit", "merge", "patch"],
    "linux":     ["linux", "ubuntu", "内核", "kernel", "systemd", "ssh", "bash", "shell"],
    "python":    ["python", "import", "pip", "conda", "torch", "tensor"],
    "network":   ["proxy", "代理", "网络", "firewall", "curl", "wget", "dns"],
    "k8s":       ["k3s", "kubernetes", "k8s", "pod", "containerd", "helm"],
    "config":    ["config", "配置", "参数", "yaml", "json", "toml"],
}

# ─── LLM Call ────────────────────────────────────────────────────────────────
def call_llm(messages: list, temperature: float = 0.7, timeout: int = 180) -> Optional[str]:
    payload = {
        "model": TEACHER["model"],
        "messages": messages,
        "max_tokens": TEACHER["max_tokens"],
        "temperature": temperature,
    }
    auth_header = []
    if TEACHER.get("api_key") and TEACHER["api_key"] != "NOT_NEEDED":
        auth_header = ["-H", f"Authorization: Bearer {TEACHER['api_key']}"]

    for attempt in range(5):
        try:
            cmd = ["curl", "-s", "--connect-timeout", str(timeout),
                   f"{TEACHER['base_url']}/chat/completions",
                   "-H", "Content-Type: application/json"] + auth_header + \
                   ["-d", json.dumps(payload, ensure_ascii=False)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30)
            if not r.stdout.strip() and attempt < 2:
                time.sleep(10)
                continue
            data = json.loads(r.stdout)
            if "choices" in data:
                return data["choices"][0]["message"]["content"]
            if attempt < 2:
                time.sleep(10)
        except Exception:
            if attempt < 4:
                time.sleep(3 * (attempt + 1))
    return None

# ─── Task Tagging ────────────────────────────────────────────────────────────
def tag_sample(messages: list) -> list:
    """Tag a sample based on its text content"""
    text = " ".join(m.get("content", "") for m in messages)
    tags = []
    for tag, keywords in TAG_MAP.items():
        for kw in keywords:
            if kw.lower() in text.lower():
                tags.append(tag)
                break
    return list(set(tags)) or ["general"]

def score_sample(sample: dict) -> float:
    """Get quality score from sample metadata"""
    q = sample.get("quality", {})
    return q.get("avg_score", q.get("score", 5.0))

# ─── Augmentation Prompts ────────────────────────────────────────────────────
REWRITE_PROMPT = """你是一个编程助手数据集增强专家。请将以下对话改写成 2 种不同的问法，保持技术意图完全不变。

规则：
- 不能修改版本号、路径、错误信息、硬件型号
- 可以改变句式和用词
- 输出格式：每行一个改写的 user message，空行分隔

原始对话：
{conversation}

输出 2 种改写（只输出 user 部分的内容，不需要 assistant）："""

CONTEXT_PROMPT = """请对以下技术对话做受控上下文替换，生成 2 个变体。

只替换以下不影响技术结论的内容：
- 路径 (/data16t/haria/xxx → /data/models/xxx)
- IP 地址 (10.10.0.180 → 10.10.0.23)
- 模型名 (my_model → qwen3.6-27b-post)

不能替换：CUDA 版本、驱动版本、错误类型、技术架构。

输出格式：每行一个完整的对话 JSON（messages 格式），空行分隔

原始对话：
{conversation}"""

MULTI_TURN_PROMPT = """请将以下单轮技术问答拆成 3-4 轮的多轮排查对话。

类型：递进型——用户补充信息，助手逐步收敛到根因。

格式：JSON messages 数组，每行一个完整对话。

原始对话：
{conversation}"""

ERROR_FIX_PROMPT = """请将以下技术错误排查拆成标准 5 段结构：现象/环境/日志/根因/修复。

并生成一个「错误摘要→根因收敛→修复命令」的新样本。

输出完整 JSON messages 格式对话。只输出 1 个。

原始对话：
{conversation}"""

CODE_REVIEW_PROMPT = """请基于以下对话，生成一个代码审查风格的训练样本。

格式要求：
- user 给出 diff 或 PR 摘要
- assistant 按 P0/P1/P2 分级给出审查意见
- 包含「是否可合并」「阻塞问题」「优化建议」

输出完整 JSON messages 格式对话。只输出 1 个。

原始对话：
{conversation}"""

PREFERENCE_PROMPT = """请基于以下对话，生成一对偏好数据 (chosen vs rejected)。

- chosen: 高质量、完整的回答
- rejected: 包含一个技术错误或遗漏关键步骤的回答

输出格式：JSON
{{"chosen": [messages], "rejected": [messages], "reason": "为什么 rejected 不够好"}}

原始对话：
{conversation}"""

# ─── Conversation to Text ────────────────────────────────────────────────────
def conv_to_text(messages: list, max_len: int = 3000) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")[:500]
        lines.append(f"[{role}]: {content}")
    text = "\n".join(lines)
    if len(text) > max_len:
        text = text[:max_len] + "\n...(truncated)"
    return text

# ─── ID Generator ────────────────────────────────────────────────────────────
_id_counter = 0
def new_id(parent_id: str, aug_type: str) -> str:
    global _id_counter
    _id_counter += 1
    return f"aug_v1_{_id_counter:06d}"

# ─── Augmentation Functions ──────────────────────────────────────────────────
def augment_rewrite(sample: dict) -> list:
    parent_id = sample.get("id", f"seed_{hash(json.dumps(sample.get('messages',[]), sort_keys=True))}")
    text = conv_to_text(sample["messages"])
    result = call_llm([
        {"role": "user", "content": REWRITE_PROMPT.format(conversation=text)}
    ], temperature=0.8)
    if not result:
        return []
    
    rewrites = [l.strip() for l in result.split("\n\n") if l.strip()]
    outputs = []
    for r in rewrites[:2]:  # max 2
        orig_user = [m for m in sample["messages"] if m["role"] == "user"]
        orig_asst = [m for m in sample["messages"] if m["role"] == "assistant"]
        new_msgs = [{"role": "system", "content": sample["messages"][0]["content"]} 
                    if sample["messages"][0]["role"] == "system" else None]
        new_msgs = [m for m in new_msgs if m]
        new_msgs.append({"role": "user", "content": r})
        if orig_asst:
            new_msgs.append(orig_asst[0])
        
        outputs.append({
            "id": new_id(parent_id, "rewrite"),
            "parent_id": parent_id,
            "augmentation": {"type": "rewrite", "method": "llm_generate", "version": "v1", "teacher_model": TEACHER["model"]},
            "tags": sample.get("tags", tag_sample(sample["messages"])),
            "messages": new_msgs,
            "quality": {"score": None, "accepted": None},
        })
    return outputs

def augment_multiturn(sample: dict) -> list:
    parent_id = sample.get("id", f"seed_{hash(json.dumps(sample.get('messages',[]), sort_keys=True))}")
    text = conv_to_text(sample["messages"])
    result = call_llm([
        {"role": "user", "content": MULTI_TURN_PROMPT.format(conversation=text)}
    ], temperature=0.7)
    if not result:
        return []
    
    # Try to parse JSON
    try:
        if "{" in result:
            parsed = json.loads(result)
            if isinstance(parsed, list):
                msgs = parsed
            elif isinstance(parsed, dict) and "messages" in parsed:
                msgs = parsed["messages"]
            else:
                msgs = parsed
        else:
            return []
    except json.JSONDecodeError:
        return []
    
    return [{
        "id": new_id(parent_id, "multi_turn"),
        "parent_id": parent_id,
        "augmentation": {"type": "multi_turn", "method": "llm_generate", "version": "v1", "teacher_model": TEACHER["model"]},
        "tags": sample.get("tags", tag_sample(sample["messages"])),
        "messages": msgs if isinstance(msgs, list) else [],
        "quality": {"score": None, "accepted": None},
    }] if isinstance(msgs, list) and msgs else []

def augment_error_fix(sample: dict) -> list:
    parent_id = sample.get("id", f"seed_{hash(json.dumps(sample.get('messages',[]), sort_keys=True))}")
    text = conv_to_text(sample["messages"])
    result = call_llm([
        {"role": "user", "content": ERROR_FIX_PROMPT.format(conversation=text)}
    ], temperature=0.6)
    if not result:
        return []
    
    try:
        if "{" in result:
            parsed = json.loads(result)
            msgs = parsed if isinstance(parsed, list) else parsed.get("messages", [])
        else:
            return []
    except json.JSONDecodeError:
        return []
    
    return [{
        "id": new_id(parent_id, "error_fix"),
        "parent_id": parent_id,
        "augmentation": {"type": "error_fix", "method": "llm_generate", "version": "v1", "teacher_model": TEACHER["model"]},
        "tags": sample.get("tags", tag_sample(sample["messages"])),
        "messages": msgs if isinstance(msgs, list) else [],
        "quality": {"score": None, "accepted": None},
    }] if isinstance(msgs, list) and msgs else []

def augment_code_review(sample: dict) -> list:
    parent_id = sample.get("id", f"seed_{hash(json.dumps(sample.get('messages',[]), sort_keys=True))}")
    text = conv_to_text(sample["messages"])
    result = call_llm([
        {"role": "user", "content": CODE_REVIEW_PROMPT.format(conversation=text)}
    ], temperature=0.6)
    if not result:
        return []
    
    try:
        if "{" in result:
            parsed = json.loads(result)
            msgs = parsed if isinstance(parsed, list) else parsed.get("messages", [])
        else:
            return []
    except json.JSONDecodeError:
        return []
    
    return [{
        "id": new_id(parent_id, "code_review"),
        "parent_id": parent_id,
        "augmentation": {"type": "code_review", "method": "llm_generate", "version": "v1", "teacher_model": TEACHER["model"]},
        "tags": sample.get("tags", tag_sample(sample["messages"])),
        "messages": msgs if isinstance(msgs, list) else [],
        "quality": {"score": None, "accepted": None},
    }] if isinstance(msgs, list) and msgs else []

# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--teacher", default="deepseek-v4-pro")
    parser.add_argument("--max-seeds", type=int, default=50)
    parser.add_argument("--multiplier", type=int, default=4, help="Approx candidates per seed")
    args = parser.parse_args()
    
    # Load seeds
    with open(args.input) as f:
        seeds = [json.loads(l) for l in f if l.strip()]
    
    # Filter by quality if available
    high_quality = [s for s in seeds if score_sample(s) >= 3.0]
    if not high_quality:
        high_quality = seeds  # use all if no scores
    high_quality = high_quality[:args.max_seeds]
    
    print(f"Seeds: {len(high_quality)} from {len(seeds)} total")
    os.makedirs(args.output_dir, exist_ok=True)
    
    all_candidates = {"rewrite": [], "multi_turn": [], "error_fix": [], "code_review": []}
    total = 0
    
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {}
        for seed in high_quality:
            futures[ex.submit(augment_rewrite, seed)] = ("rewrite", seed)
            futures[ex.submit(augment_multiturn, seed)] = ("multi_turn", seed)
            futures[ex.submit(augment_error_fix, seed)] = ("error_fix", seed)
            futures[ex.submit(augment_code_review, seed)] = ("code_review", seed)
        
        for f in as_completed(futures):
            atype, seed = futures[f]
            try:
                candidates = f.result()
                all_candidates[atype].extend(candidates)
                total += len(candidates)
                print(f"  [{atype}] +{len(candidates)} candidates (total {total})", flush=True)
            except Exception as e:
                print(f"  [{atype}] ERROR: {e}", flush=True)
    
    # Save each type
    for atype, candidates in all_candidates.items():
        outfile = os.path.join(args.output_dir, f"{atype}.jsonl")
        with open(outfile, "w") as f:
            for c in candidates:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"Saved {atype}: {len(candidates)} → {outfile}")
    
    # Save rejected placeholder
    with open(os.path.join(args.output_dir, "rejected.jsonl"), "w") as f:
        f.write("")  # will be filled by validate step
    
    print(f"\nTotal candidates: {total}")
    print(f"Output: {args.output_dir}/")

if __name__ == "__main__":
    main()
