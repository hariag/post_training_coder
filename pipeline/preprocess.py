#!/usr/bin/env python3
"""
Pre-processing pipeline: clean data BEFORE scoring to avoid quality degradation.
Fixes: secrets, tool output spam, short/error responses, dedup.
"""
import json, re, hashlib
from pathlib import Path
from collections import defaultdict

INP = Path("/root/post_training_coder/data/output/posttraining_coder_dataset.jsonl")
OUT = Path("/root/post_training_coder/data/output/preprocessed_dataset.jsonl")

REDACT_MAP = {
    "Fante@666": "***PWD***",
    "tYuvrQYLMq0ir6Len1Cg": "***PWD***",
}
REDACT_RE = [
    (re.compile(r'sk-[A-Za-z0-9]{20,}'), "***OPENAI_KEY***"),
    (re.compile(r'sk-ant-[A-Za-z0-9_-]{20,}'), "***ANTHROPIC_KEY***"),
    (re.compile(r'AIza[0-9A-Za-z\-_]{35}'), "***GOOGLE_KEY***"),
    (re.compile(r'ghp_[A-Za-z0-9]{36}'), "***GITHUB_TOKEN***"),
    (re.compile(r'gho_[A-Za-z0-9]{36}'), "***GITHUB_TOKEN***"),
    (re.compile(r'Bearer\s+[A-Za-z0-9\-_]{20,}'), "Bearer ***TOKEN***"),
    (re.compile(r'dckr_pat_[A-Za-z0-9_-]{20,}'), "***DOCKER_TOKEN***"),
]


def redact(text: str) -> str:
    for pattern, replacement in REDACT_RE:
        text = pattern.sub(replacement, text)
    for secret, replacement in REDACT_MAP.items():
        text = text.replace(secret, replacement)
    return text


def is_pure_tool_output(text: str) -> bool:
    """Heuristic: is this user message just raw tool output, not a real prompt?"""
    if len(text) < 20:
        return False
    lines = text.strip().split("\n")
    if len(lines) < 5:
        return False
    # Line-numbered file contents
    numbered = sum(1 for l in lines if re.match(r'^\s*\d+[\t→\s]\S', l))
    if numbered > len(lines) * 0.5:
        return True
    # Excessive log timestamps
    log_ts = sum(1 for l in lines if re.match(r'^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}', l))
    if log_ts > 3:
        return True
    # Docker ps / nvidia-smi dumps
    if text.startswith("CONTAINER ID") or "+-" in text[:200] and "|" in text[:200]:
        return True
    return False


def collapse_tool_outputs(messages: list) -> list:
    """Merge consecutive user messages that are pure tool output into previous user prompt.
    Keep the first user prompt + last assistant response as the evaluable pair."""
    cleaned = []
    tool_buffer = []
    
    for m in messages:
        if m["role"] == "user" and is_pure_tool_output(m["content"]):
            tool_buffer.append(m)
        else:
            if tool_buffer and cleaned and cleaned[-1]["role"] == "assistant":
                # Drop isolated tool outputs after assistant (they're responses to tool calls)
                pass
            elif tool_buffer and cleaned and cleaned[-1]["role"] == "user":
                # Merge tool output into previous user message as context
                tool_text = "\n".join(t["content"][:500] for t in tool_buffer[:3])
                cleaned[-1]["content"] += f"\n\n[工具输出]\n{tool_text}"
            elif tool_buffer:
                # Standalone tool output with no prior context - keep as user
                cleaned.extend(tool_buffer)
            tool_buffer = []
            cleaned.append(m)
    
    return cleaned


def is_short_or_error(text: str) -> str:
    """Returns reason if response is too short or an error, else None."""
    t = text.strip()
    if len(t) < 50:
        return "too_short"
    first_200 = t[:200].lower()
    if any(kw in first_200 for kw in ["api error", "error 400", "error 500", "<tool_use_error>"]):
        return "error_response"
    if t.startswith("Traceback") or "Traceback (most recent call last)" in t[:500]:
        return "error_response"
    return None


def main():
    with open(INP) as f:
        entries = [json.loads(l) for l in f]
    
    print(f"Input: {len(entries)} entries")
    
    cleaned = []
    removed_reasons = defaultdict(int)
    seen_hashes = set()
    
    for e in entries:
        msgs = e["messages"]
        
        # 1. Redact secrets in all messages
        for m in msgs:
            m["content"] = redact(m["content"])
        
        # 2. Collapse tool output spam
        msgs = collapse_tool_outputs(msgs)
        
        # 3. Filter entries with short/error responses
        has_bad_response = False
        for m in msgs:
            if m["role"] == "assistant":
                reason = is_short_or_error(m["content"])
                if reason:
                    removed_reasons[reason] += 1
                    has_bad_response = True
                    break
        if has_bad_response:
            continue
        
        # 4. Must have at least one meaningful user-assistant pair
        user_msgs = [m for m in msgs if m["role"] == "user" and len(m["content"]) > 30]
        asst_msgs = [m for m in msgs if m["role"] == "assistant" and len(m["content"]) > 50]
        if len(user_msgs) < 1 or len(asst_msgs) < 1:
            removed_reasons["no_valid_pair"] += 1
            continue
        
        # 5. Deduplicate (by content hash)
        content_hash = hashlib.md5(
            json.dumps([{"role": m["role"], "content": m["content"][:200]} for m in msgs], 
                       ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        if content_hash in seen_hashes:
            removed_reasons["duplicate"] += 1
            continue
        seen_hashes.add(content_hash)
        
        # Update metadata
        e["metadata"]["preprocessed"] = True
        cleaned.append(e)
    
    print(f"Output: {len(cleaned)} entries ({len(entries)-len(cleaned)} removed)")
    print(f"\nRemoval reasons:")
    for reason, count in sorted(removed_reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")
    
    with open(OUT, "w") as f:
        for e in cleaned:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    
    print(f"\nSaved: {OUT} ({OUT.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
