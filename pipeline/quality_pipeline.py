#!/usr/bin/env python3
"""
Post-training dataset quality improvement pipeline.

Stage 1: Collection (cron job)
Stage 2: Quality scoring via local LLM (qwen3.6-27b @ LiteLLM)
Stage 3: Response rewriting for medium-quality samples (deepseek-v4-pro)
Stage 4: Data augmentation via evol-instruct (deepseek-v4-pro)

Usage:
  python3 quality_pipeline.py --stage collect     # Re-collect from all machines
  python3 quality_pipeline.py --stage score        # Score with local LLM
  python3 quality_pipeline.py --stage rewrite      # Rewrite medium-quality with deepseek
  python3 quality_pipeline.py --stage augment      # Evol-instruct augmentation
  python3 quality_pipeline.py --stage all          # Run all stages
"""
import json, os, re, time, subprocess, argparse, random
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

PROJECT = Path("/root/post_training_coder")
RAW = PROJECT / "data/raw"
OUT = PROJECT / "data/output"
OUT.mkdir(exist_ok=True)

# LLM endpoints
LOCAL_LLM = {
    "base_url": "http://10.10.0.180:8000/v1",
    "api_key": "NOT_NEEDED",
    "model": "qwen3.6-27b",
    "max_tokens": 4096,  # qwen3.6 reasoning model needs ~3k tokens for reasoning + text
}

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK = {
    "base_url": "https://api.deepseek.com/v1",
    "api_key": DEEPSEEK_API_KEY,
    "model": "deepseek-v4-pro",
    "max_tokens": 4096,
}


def call_llm(llm_config: dict, messages: list, temperature: float = 0.0, timeout: int = 120) -> Optional[str]:
    """Call an OpenAI-compatible LLM endpoint."""
    payload = {
        "model": llm_config["model"],
        "messages": messages,
        "max_tokens": llm_config["max_tokens"],
        "temperature": temperature,
    }
    try:
        for attempt in range(5):
            headers = ["-H", "Content-Type: application/json"]
            api_key = llm_config.get("api_key", "")
            if api_key and api_key != "NOT_NEEDED":
                headers.extend(["-H", f"Authorization: Bearer {api_key}"])

            r = subprocess.run(
                ["curl", "-s", "--connect-timeout", str(timeout),
                 f"{llm_config['base_url']}/chat/completions",
                 *headers,
                 "-d", json.dumps(payload, ensure_ascii=False)],
                capture_output=True, text=True, timeout=timeout + 120
            )
            if r.stdout.strip():
                break
            if attempt < 2:
                time.sleep(10)
        data = json.loads(r.stdout)
        if "choices" not in data:
            err = data.get('error', r.stdout[:200] if r.stdout else 'EMPTY RESPONSE')
            print(f"  LLM error: {err}", flush=True)
            return None
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"  LLM exception: {e}")
        return None


# ════════════════════════════════════════════
# STAGE 2: QUALITY SCORING (local LLM)
# ════════════════════════════════════════════

SCORE_PROMPT = """请作为代码数据质检员，为下面回答按 1-5 分评分。
维度：correctness, helpfulness, code_quality, completeness。
只返回单个 JSON 对象，格式如下：
{{"correctness": 1-5, "helpfulness": 1-5, "code_quality": 1-5, "completeness": 1-5}}

用户:
{user_prompt}

回答:
{assistant_response}

JSON:"""


def parse_score_response(text: str) -> Optional[list]:
    """Parse score JSON robustly and return [c,h,q,comp] scores."""
    if not text:
        return None

    # Try direct JSON first.
    candidates = []
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        candidates.append(text)

    # Fallback: extract JSON object from markdown/codefence text.
    candidates.extend(re.findall(r"\{[\s\S]*?\}", text))

    for blob in candidates:
        try:
            obj = json.loads(blob)
        except Exception:
            continue
        keys = ["correctness", "helpfulness", "code_quality", "completeness"]
        if not all(k in obj for k in keys):
            continue
        try:
            vals = [int(obj[k]) for k in keys]
        except Exception:
            continue
        if all(1 <= v <= 5 for v in vals):
            return vals

    # Last fallback: old numeric extraction.
    nums = re.findall(r"(\d+)", text)
    vals = [int(n) for n in nums if 1 <= int(n) <= 5]
    return vals[:4] if len(vals) >= 4 else None


def extract_recent_pairs(messages: list, max_pairs: int = 2):
    pairs = []
    for i in range(1, len(messages)):
        if messages[i]["role"] == "assistant" and messages[i - 1]["role"] == "user":
            pairs.append((messages[i - 1]["content"], messages[i]["content"]))
    return pairs[-max_pairs:]


def score_conversation(entry: dict) -> Optional[dict]:
    """Score a single conversation using local LLM. Returns scored entry or None."""
    messages = entry["messages"]

    pairs = extract_recent_pairs(messages, max_pairs=2)
    valid_pairs = [(u, a) for (u, a) in pairs if len(u) >= 20 and len(a) >= 50]
    if not valid_pairs:
        return None

    pair_scores = []
    raw_responses = []
    for user_msg, asst_msg in valid_pairs:
        prompt = SCORE_PROMPT.format(
            user_prompt=user_msg[:1500],
            assistant_response=asst_msg[:1200],
        )
        result = call_llm(LOCAL_LLM, [{"role": "user", "content": prompt}], temperature=0.0, timeout=600)
        if not result or result == "None":
            continue
        scores = parse_score_response(result)
        if not scores:
            continue
        pair_scores.append(scores)
        raw_responses.append(result)

    if not pair_scores:
        return None

    # Average each dimension across last 1-2 valid pairs.
    dim_avg = [round(sum(s[i] for s in pair_scores) / len(pair_scores), 2) for i in range(4)]
    overall = round(sum(dim_avg) / 4, 2)
    entry["quality"] = {
        "avg_score": overall,
        "detail_scores": dim_avg,
        "scoring_pairs": len(pair_scores),
        "raw_response": raw_responses[-1],
        "scored_at": datetime.now().isoformat(),
    }
    return entry


def stage_score(input_file: Path, output_file: Path, max_concurrent: int = 4):
    """Score all conversations with local LLM."""
    with open(input_file) as f:
        entries = [json.loads(l) for l in f]
    
    print(f"Scoring {len(entries)} entries with {LOCAL_LLM['model']} (concurrency={max_concurrent})")
    
    scored = []
    failed = 0
    with ThreadPoolExecutor(max_workers=max_concurrent) as ex:
        futures = {ex.submit(score_conversation, e): i for i, e in enumerate(entries)}
        for f in as_completed(futures):
            i = futures[f]
            result = f.result()
            if result:
                scored.append(result)
            else:
                failed += 1
            if (len(scored) + failed) % 10 == 0:
                print(f"  Progress: {len(scored)} scored, {failed} failed", flush=True)
    
    print(f"Scored: {len(scored)}, Failed: {failed}")
    
    # Sort by score
    scored.sort(key=lambda e: e.get("quality", {}).get("avg_score", 0), reverse=True)
    
    # Distribution
    bands = {"5.0-4.5": 0, "4.5-4.0": 0, "4.0-3.5": 0, "3.5-3.0": 0, "3.0-0": 0}
    for e in scored:
        s = e.get("quality", {}).get("avg_score", 0)
        if s >= 4.5: bands["5.0-4.5"] += 1
        elif s >= 4.0: bands["4.5-4.0"] += 1
        elif s >= 3.5: bands["4.0-3.5"] += 1
        elif s >= 3.0: bands["3.5-3.0"] += 1
        else: bands["3.0-0"] += 1
    
    print("Score distribution:", json.dumps(bands))
    
    with open(output_file, "w") as f:
        for e in scored:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    
    return scored, bands


# ════════════════════════════════════════════
# STAGE 3: RESPONSE REWRITING (deepseek)
# ════════════════════════════════════════════

REWRITE_PROMPT = """你是一个专家级编程助手。请改进以下AI回答，使其更加正确、清晰、完整。

改进要求：
1. 修正任何代码错误或逻辑问题
2. 增加必要的代码注释和文档
3. 补充遗漏的细节和边界情况
4. 保持原有的技术深度和风格

用户问题：
{user_prompt}

原始回答：
{original_response}

请直接给出改进后的完整回答（不要包含"这是改进后的回答"之类的开场白）："""


def rewrite_response(user_prompt: str, original_response: str, entry_meta: dict) -> Optional[dict]:
    """Rewrite a medium-quality response using deepseek."""
    prompt = REWRITE_PROMPT.format(
        user_prompt=user_prompt[:3000],
        original_response=original_response[:5000]
    )
    
    result = call_llm(DEEPSEEK, [{"role": "user", "content": prompt}], temperature=0.3, timeout=180)
    if not result or len(result) < 50:
        return None
    
    return {
        "role": "assistant",
        "content": result.strip(),
        "_rewritten": True,
        "_original_score": entry_meta.get("quality", {}).get("avg_score", 0),
    }


def stage_rewrite(input_file: Path, output_file: Path, score_threshold: float = 4.0):
    """Rewrite medium-quality responses (score 3.0 - 4.0)."""
    with open(input_file) as f:
        entries = [json.loads(l) for l in f]
    
    # Find medium-quality entries: score between 3.0 and score_threshold
    medium = [e for e in entries 
              if 3.0 <= e.get("quality", {}).get("avg_score", 0) < score_threshold]
    
    print(f"Rewriting {len(medium)} medium-quality entries (score 3.0-{score_threshold})")
    
    rewritten_count = 0
    for entry in medium:
        messages = entry["messages"]
        for i in range(1, len(messages)):
            if messages[i]["role"] == "assistant" and messages[i-1]["role"] == "user":
                new_response = rewrite_response(
                    messages[i-1]["content"],
                    messages[i]["content"],
                    entry
                )
                if new_response:
                    messages[i] = new_response
                    rewritten_count += 1
        
        if rewritten_count % 10 == 0 and rewritten_count > 0:
            print(f"  Rewritten {rewritten_count} responses...")
    
    print(f"Total rewritten: {rewritten_count} responses")
    
    # Save all entries (high-quality kept as-is, medium rewritten)
    # Mark high-quality entries
    for e in entries:
        s = e.get("quality", {}).get("avg_score", 0)
        e["_tier"] = "gold" if s >= score_threshold else "silver" if s >= 3.0 else "bronze"
    
    with open(output_file, "w") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    
    return entries


# ════════════════════════════════════════════
# STAGE 4: DATA AUGMENTATION (deepseek evol-instruct)
# ════════════════════════════════════════════

AUGMENT_PROMPTS = {
    "deepen": """你是一个编程训练数据生成器。请将以下编程问题深度化——增加约束条件、边界情况和复杂度，使其更具挑战性。

原始问题：
{user_prompt}

请生成一个更深度的变体问题（只返回问题本身，不要回答）：""",

    "broaden": """你是一个编程训练数据生成器。请将以下编程问题广度化——扩展到相关领域或技术栈，生成一个新的编程问题。

原始问题：
{user_prompt}

请生成一个跨领域的变体问题（只返回问题本身，不要回答）：""",

    "concretize": """你是一个编程训练数据生成器。请将以下编程问题具体化——添加具体的技术栈、文件路径、错误信息等上下文，使其更贴近真实开发场景。

原始问题：
{user_prompt}

请生成一个更具体的变体问题（只返回问题本身，不要回答）：""",
}

ANSWER_PROMPT = """你是一个专家级编程助手。请回答以下编程问题。提供清晰、完整、有代码的解决方案。

{augmented_prompt}"""


def augment_entry(entry: dict) -> list:
    """Generate augmented variants of a high-quality entry."""
    messages = entry["messages"]
    results = []
    
    # Find the first user prompt (the core question)
    first_user = None
    for m in messages:
        if m["role"] == "user":
            first_user = m["content"]
            break
    
    if not first_user or len(first_user) < 30:
        return []
    
    for aug_type, aug_prompt_template in AUGMENT_PROMPTS.items():
        prompt = aug_prompt_template.format(user_prompt=first_user[:2000])
        
        new_question = call_llm(DEEPSEEK, [{"role": "user", "content": prompt}], temperature=0.65, timeout=120)
        if not new_question or len(new_question) < 20:
            continue
        if new_question.strip() == first_user.strip():
            continue
        
        # Generate a new answer for the augmented question
        answer_prompt = ANSWER_PROMPT.format(augmented_prompt=new_question)
        new_answer = call_llm(DEEPSEEK, [{"role": "user", "content": answer_prompt}], temperature=0.4, timeout=180)
        if not new_answer or len(new_answer) < 50:
            continue
        if "```" not in new_answer and len(new_answer) < 150:
            continue
        
        results.append({
            "messages": [
                {"role": "system", "content": messages[0]["content"] if messages[0]["role"] == "system" else "You are an expert coding assistant."},
                {"role": "user", "content": new_question.strip()},
                {"role": "assistant", "content": new_answer.strip()},
            ],
            "metadata": {
                "source": f"augmented/{aug_type}",
                "user": entry["metadata"]["user"],
                "machine": entry["metadata"]["machine"],
                "tool": "augmented",
                "num_turns": 2,
                "is_subagent": False,
                "parent_source": entry["metadata"]["source"],
                "aug_type": aug_type,
            }
        })
    
    return results


def stage_augment(input_file: Path, output_file: Path, max_augment: int = 50):
    """Augment high-quality entries to increase dataset diversity."""
    with open(input_file) as f:
        entries = [json.loads(l) for l in f]
    
    # Select top-quality entries for augmentation (must have explicit quality score)
    gold = [e for e in entries if e.get("_tier") == "gold"]
    high_scored = [e for e in entries if e.get("quality", {}).get("avg_score", 0) >= 4.3]
    # Keep order stable and avoid duplicates.
    merged = gold + high_scored
    unique = []
    seen_src = set()
    for e in merged:
        src = e.get("metadata", {}).get("source", "")
        if src in seen_src:
            continue
        seen_src.add(src)
        unique.append(e)
    candidates = unique
    
    # Pick diverse candidates (from different tools/users)
    seen_users = set()
    diverse = []
    # First pass: one sample per user/tool bucket.
    for e in sorted(candidates, key=lambda x: x.get("quality", {}).get("avg_score", 0), reverse=True):
        key = f"{e['metadata']['user']}_{e['metadata']['tool']}"
        if key in seen_users:
            continue
        diverse.append(e)
        seen_users.add(key)
    # Second pass: fill remaining slots by score.
    if len(diverse) < max_augment:
        seen_src = {x["metadata"].get("source", "") for x in diverse}
        for e in sorted(candidates, key=lambda x: x.get("quality", {}).get("avg_score", 0), reverse=True):
            src = e["metadata"].get("source", "")
            if src in seen_src:
                continue
            diverse.append(e)
            seen_src.add(src)
            if len(diverse) >= max_augment:
                break
    
    print(f"Augmenting from {len(diverse)} diverse source entries (max {max_augment} new)")
    
    augmented = []
    seen_hash = set()
    for entry in diverse[:max_augment]:
        new_entries = augment_entry(entry)
        for x in new_entries:
            h = json.dumps(x["messages"], ensure_ascii=False, sort_keys=True)
            if h in seen_hash:
                continue
            seen_hash.add(h)
            augmented.append(x)
        if len(augmented) >= max_augment:
            break
    
    print(f"Generated {len(augmented)} augmented entries")
    
    # Merge with original entries
    all_entries = entries + augmented
    
    with open(output_file, "w") as f:
        for e in all_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    
    print(f"Total entries: {len(all_entries)} (original: {len(entries)}, augmented: {len(augmented)})")
    return all_entries


# ════════════════════════════════════════════
# STAGE 1: COLLECTION (cron job)
# ════════════════════════════════════════════

COLLECT_MACHINES = [
    ("172.16.20.215", ["root", "haria"], ["claude", "codex", "gemini", "hermes"]),
    ("10.10.0.180", ["root"], ["claude", "hermes", "litellm"]),
    ("103.79.79.241", ["root", "haria"], ["claude", "hermes"]),
    ("localhost", ["root"], ["claude", "hermes"]),
]

TOOL_PATHS = {
    "claude": ".claude/projects",
    "codex": ".codex/sessions",
    "gemini": ".gemini/tmp",
    "hermes": ".hermes/sessions",
    "litellm": "data16t/litellm/callbacks_logs",
}


def stage_collect():
    """Rsync all machines, then run pipeline_v2.py to parse."""
    print(f"=== Collection started at {datetime.now()} ===")
    
    # Import and run pipeline_v2
    import importlib.util
    spec = importlib.util.spec_from_file_location("pipeline_v2", PROJECT / "pipeline/pipeline_v2.py")
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    pipeline.main()
    
    print(f"=== Collection complete ===")


# ════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Dataset quality pipeline")
    parser.add_argument("--stage", choices=["collect", "score", "rewrite", "augment", "all"],
                        default="all", help="Pipeline stage to run")
    parser.add_argument("--input", default=None, help="Input file (defaults to auto-detect)")
    parser.add_argument("--output", default=None, help="Output file")
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if args.stage in ("collect", "all"):
        # First, check if we need to pull new data
        need_pull = True
        if need_pull:
            print("Running rsync collection from all machines...")
            for machine, users, tools in COLLECT_MACHINES:
                for user in users:
                    home = "/root" if user == "root" else f"/home/{user}"
                    for tool in tools:
                        if machine == "localhost" and tool == "hermes":
                            # Already pulled, skip
                            continue
                        tool_path = f"{home}/{TOOL_PATHS[tool]}"
                        dest = RAW / f"{machine}_{user}_{tool}"
                        print(f"  Pulling {machine}:{tool_path} -> {dest}")
                        dest.mkdir(parents=True, exist_ok=True)
                        
                        if machine == "localhost":
                            subprocess.run(["rsync", "-avz", f"{tool_path}/", str(dest) + "/"],
                                         capture_output=True, timeout=60)
                        else:
                            subprocess.run([
                                "rsync", "-avz", "--timeout=10",
                                "-e", "ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no",
                                f"root@{machine}:{tool_path}/", str(dest) + "/"
                            ], capture_output=True, timeout=120)
        
        # Parse
        import importlib.util
        spec = importlib.util.spec_from_file_location("pipeline_v2", PROJECT / "pipeline/pipeline_v2.py")
        pipeline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pipeline)
        pipeline.main()
        
        in_file = OUT / "posttraining_coder_dataset.jsonl"
    else:
        in_file = Path(args.input) if args.input else OUT / "posttraining_coder_dataset.jsonl"
    
    if args.stage in ("score", "all"):
        out_file = Path(args.output) if args.output else OUT / f"scored_{timestamp}.jsonl"
        stage_score(in_file, out_file)
        in_file = out_file
    
    if args.stage in ("rewrite", "all"):
        out_file = Path(args.output) if args.output else OUT / f"rewritten_{timestamp}.jsonl"
        stage_rewrite(in_file, out_file)
        in_file = out_file
    
    if args.stage in ("augment", "all"):
        out_file = Path(args.output) if args.output else OUT / f"augmented_{timestamp}.jsonl"
        stage_augment(in_file, out_file)
    
    print(f"\nFinal output: {in_file}")


if __name__ == "__main__":
    main()
