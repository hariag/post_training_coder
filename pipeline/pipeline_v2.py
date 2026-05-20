#!/usr/bin/env python3
"""
Unified pipeline v2: Parse Claude Code, Codex, Gemini, Hermes Agent sessions
into Qwen3.6 ChatML format for post-training dataset.
"""
import json, re, os, hashlib
from pathlib import Path
from collections import defaultdict

RAW = Path("/root/post_training_coder/data/raw")
OUT = Path("/root/post_training_coder/data/output")
OUT.mkdir(exist_ok=True)

SENSITIVE_PATTERNS = [
    r'sk-[A-Za-z0-9]{20,}', r'sk-ant-[A-Za-z0-9_-]{20,}',
    r'AIza[0-9A-Za-z\-_]{35}', r'api[_-]?key\s*[:=]\s*["\'][^"\']+["\']',
    r'Bearer\s+[A-Za-z0-9\-_]{20,}', r'ghp_[A-Za-z0-9]{36}', r'gho_[A-Za-z0-9]{36}',
    r'tYuvrQYLMq0ir6Len1Cg',  # Known password in sessions
    r'Fante@666',              # Known password
]
SYSTEM_PROMPT = "You are an expert coding assistant. You help users solve programming problems, debug code, design systems, and implement features. Provide clear, well-documented code solutions."


def extract_source_info(rel_path):
    """Extract machine, user, tool from dir name like '172.16.20.215_haria_codex'"""
    dirname = rel_path.parts[0]
    segments = dirname.split("_")
    if len(segments) >= 2:
        user = segments[-2]
        tool = segments[-1]
        machine = "_".join(segments[:-2]) if len(segments) > 2 else "localhost"
    else:
        user, tool, machine = "unknown", "unknown", "unknown"
    return machine, user, tool


def has_code(text):
    if not text:
        return False
    if re.search(r"```[\w+-]*\n", text):
        return True
    # Handle responses without fenced code blocks.
    code_hints = [
        r"\bdef\s+\w+\s*\(",
        r"\bclass\s+\w+\s*[:(]",
        r"\bimport\s+\w+",
        r"\bSELECT\b.+\bFROM\b",
        r"\b(function|const|let|var)\b",
        r"\bif\s+__name__\s*==\s*[\"']__main__[\"']",
    ]
    return any(re.search(p, text, re.IGNORECASE | re.DOTALL) for p in code_hints)


def has_sensitive(text):
    return any(re.search(p, text, re.IGNORECASE) for p in SENSITIVE_PATTERNS)


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive blank lines while keeping readability.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def looks_like_tool_dump(text: str) -> bool:
    if not text or len(text) < 200:
        return False
    lines = text.splitlines()
    if len(lines) < 12:
        return False
    log_like = sum(
        1 for l in lines
        if re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}", l) or l.startswith("$ ")
    )
    numbered = sum(1 for l in lines if re.match(r"^\s*\d+\s+\S+", l))
    return (log_like / len(lines) > 0.35) or (numbered / len(lines) > 0.5)


def extract_user_assistant_pairs(turns):
    pairs = []
    last_user = None
    for t in turns:
        role = t.get("role")
        content = normalize_text(t.get("content", ""))
        if not content:
            continue
        if role == "user":
            last_user = content
        elif role == "assistant" and last_user:
            pairs.append((last_user, content))
            last_user = None
    return pairs


# ════════════════════════════════════════════
# PARSERS
# ════════════════════════════════════════════

def parse_claude_jsonl(filepath):
    """Parse Claude Code JSONL session files."""
    with open(filepath) as f:
        lines = f.readlines()
    if not lines:
        return []
    
    messages = []
    for line in lines:
        try:
            obj = json.loads(line.strip())
        except:
            continue
        t = obj.get("type")
        msg = obj.get("message", {})
        messages.append({
            "type": t,
            "content": msg.get("content", ""),
            "role": msg.get("role", ""),
        })
    
    turns = []
    current = None
    for m in messages:
        if m["type"] == "user":
            text = ""
            if isinstance(m["content"], str):
                text = m["content"]
            elif isinstance(m["content"], list):
                parts = []
                for item in m["content"]:
                    if item.get("type") == "tool_result":
                        rc = item.get("content", "")
                        if isinstance(rc, list):
                            parts.extend(rci.get("text","") for rci in rc if isinstance(rci, dict))
                        elif isinstance(rc, str):
                            parts.append(rc)
                    elif item.get("type") == "text":
                        parts.append(item.get("text", ""))
                text = "\n".join(parts)
            if current and current.get("asst"):
                turns.append(current)
            current = {"user": text.strip() if text else None, "asst": "", "tools": []}
        elif m["type"] == "assistant":
            if not current:
                current = {"user": None, "asst": "", "tools": []}
            if isinstance(m["content"], list):
                for item in m["content"]:
                    if item.get("type") == "text":
                        current["asst"] += item.get("text", "")
                    elif item.get("type") == "tool_use":
                        current["tools"].append({"name": item.get("name",""), "input": item.get("input",{})})
    if current and current.get("asst"):
        turns.append(current)
    
    return _turns_to_messages(turns)


def parse_hermes_session(filepath):
    """Parse Hermes Agent session JSON files."""
    with open(filepath) as f:
        data = json.load(f)
    
    messages = data.get("messages", [])
    if not messages:
        return []
    
    # Filter to only user/assistant roles, skip tool/system
    filtered = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not filtered:
        return []
    
    # Build turns: consecutive same-role messages are merged
    turns = []
    current = None
    for m in filtered:
        role = m["role"]
        content = m.get("content", "")
        if isinstance(content, list):
            # Some messages have content as list of text blocks
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    parts.append(item)
            content = "\n".join(parts)
        
        if current and current["role"] == role:
            current["content"] += "\n\n" + content
        else:
            if current:
                turns.append(current)
            current = {"role": role, "content": content}
    if current:
        turns.append(current)
    
    return turns


def parse_codex_jsonl(filepath):
    """Parse Codex CLI session JSONL (rollout format)."""
    with open(filepath) as f:
        lines = f.readlines()
    if not lines:
        return []
    
    # Extract response_items with user/assistant roles
    items = []
    for line in lines:
        try:
            obj = json.loads(line.strip())
        except:
            continue
        if obj.get("type") != "response_item":
            continue
        payload = obj.get("payload", {})
        role = payload.get("role", "")
        if role not in ("user", "assistant"):
            continue
        content = payload.get("content", [])
        # Extract text from content blocks
        text_parts = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") in ("input_text", "output_text", "text"):
                        text_parts.append(block.get("text", ""))
                    elif "text" in block:
                        text_parts.append(block["text"])
        elif isinstance(content, str):
            text_parts.append(content)
        text = "\n".join(text_parts).strip()
        if text:
            items.append({"role": role, "content": text})
    
    if not items:
        return []
    
    # Merge consecutive same-role
    turns = []
    for item in items:
        if turns and turns[-1]["role"] == item["role"]:
            turns[-1]["content"] += "\n\n" + item["content"]
        else:
            turns.append(item)
    
    return turns


def parse_gemini_jsonl(filepath):
    """Parse Gemini CLI session JSONL files."""
    with open(filepath) as f:
        lines = f.readlines()
    if not lines:
        return []
    
    # Role mapping
    role_map = {"user": "user", "gemini": "assistant"}
    
    messages = []
    for line in lines:
        try:
            obj = json.loads(line.strip())
        except:
            continue
        t = obj.get("type", "")
        if t not in ("user", "gemini"):
            continue
        role = role_map.get(t)
        content = obj.get("content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
            content = "\n".join(parts)
        if content and role:
            messages.append({"role": role, "content": content.strip()})
    
    if not messages:
        return []
    
    # Merge consecutive same-role
    turns = []
    for m in messages:
        if turns and turns[-1]["role"] == m["role"]:
            turns[-1]["content"] += "\n\n" + m["content"]
        else:
            turns.append(m)
    
    return turns


def parse_litellm_logs(filepath):
    """Parse LiteLLM proxy log JSONL (from log_proxy.py).

    Return a list of independent conversations (one per JSONL line) to avoid
    mixing unrelated requests into synthetic multi-turn chats.
    """
    with open(filepath) as f:
        lines = f.readlines()
    if not lines:
        return []

    conversations = []
    for idx, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line.strip())
        except:
            continue

        messages = obj.get("messages", [])
        response = obj.get("response", {})
        choices = response.get("choices", [])
        assistant_content = ""
        if choices:
            msg = choices[0].get("message", {})
            assistant_content = normalize_text(msg.get("content") or msg.get("reasoning_content", "") or "")

        # Build turns
        turns = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict):
                        parts.append(item.get("text", str(item)))
                    else:
                        parts.append(str(item))
                content = "\n".join(parts)
            content = normalize_text(str(content))
            if content and role in ("user", "assistant", "system"):
                turns.append({"role": role, "content": content})

        if assistant_content and not (turns and turns[-1]["role"] == "assistant" and turns[-1]["content"] == assistant_content):
            turns.append({"role": "assistant", "content": assistant_content.strip()})

        if turns:
            conversations.append({
                "turns": turns,
                "line_no": idx,
            })

    return conversations


def _turns_to_messages(turns):
    """Convert legacy turn format to messages list."""
    msgs = []
    for turn in turns:
        ut = (turn.get("user") or "").strip()
        at = (turn.get("asst") or "").strip()
        if turn.get("tools"):
            tool_str = "\n".join(
                f'<tool_call name="{tc["name"]}">{json.dumps(tc["input"], ensure_ascii=False)}</tool_call>'
                for tc in turn["tools"]
            )
            at = at + "\n" + tool_str if at else tool_str
        if ut:
            msgs.append({"role": "user", "content": ut})
        if at:
            msgs.append({"role": "assistant", "content": at})
    return msgs


# ════════════════════════════════════════════
# QUALITY FILTER
# ════════════════════════════════════════════

def quality_filter(turns):
    """Filter low-quality conversations."""
    pairs = extract_user_assistant_pairs(turns)

    # Must contain at least one valid user->assistant exchange.
    if len(pairs) < 1:
        return False

    # Require at least one substantial answer and one coding signal.
    substantial_pairs = [(u, a) for u, a in pairs if len(u) >= 20 and len(a) >= 50]
    if not substantial_pairs:
        return False
    if not any(has_code(a) for _, a in substantial_pairs):
        return False

    # No sensitive info.
    if any(has_sensitive(normalize_text(t.get("content", ""))) for t in turns):
        return False

    # Drop obvious log/tool dumps.
    long_blobs = [normalize_text(t.get("content", "")) for t in turns if len(normalize_text(t.get("content", ""))) > 1500]
    if long_blobs and all(looks_like_tool_dump(x) for x in long_blobs):
        return False

    # Not >30% tool calls.
    tc = sum(normalize_text(t.get("content", "")).count("<tool_call") for t in turns)
    tl = sum(normalize_text(t.get("content", "")).count("\n") + 1 for t in turns)
    if tl > 0 and tc / tl > 0.3:
        return False

    return True


# ════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════

def main():
    # Discover all files
    parser_map = {}
    
    # Claude Code JSONL
    for f in sorted(RAW.rglob("*_claude/**/*.jsonl")):
        parser_map[f] = ("claude_code", parse_claude_jsonl)
    
    # Hermes sessions
    for f in sorted(RAW.rglob("*_hermes/session_*.json")):
        parser_map[f] = ("hermes", parse_hermes_session)
    
    # Codex sessions
    for f in sorted(RAW.rglob("*_codex/**/rollout-*.jsonl")):
        parser_map[f] = ("codex", parse_codex_jsonl)
    
    # Gemini sessions
    for f in sorted(RAW.rglob("*_gemini/**/session-*.jsonl")):
        parser_map[f] = ("gemini", parse_gemini_jsonl)

    # LiteLLM proxy logs
    for f in sorted(RAW.rglob("*_litellm/**/*.jsonl")):
        parser_map[f] = ("litellm", parse_litellm_logs)

    print(f"Discovered {len(parser_map)} files total")
    by_tool = defaultdict(int)
    for f, (tool, _) in parser_map.items():
        by_tool[tool] += 1
    for tool, count in sorted(by_tool.items()):
        print(f"  {tool}: {count} files")
    
    # Parse all
    all_conversations = []
    for filepath, (tool, parser) in sorted(parser_map.items()):
        try:
            turns = parser(filepath)
        except Exception as e:
            print(f"  ERROR parsing {filepath.relative_to(RAW)}: {e}")
            continue
        
        machine, user, _ = extract_source_info(filepath.relative_to(RAW))
        is_subagent = "subagents" in str(filepath)
        src = str(filepath.relative_to(RAW))

        if tool == "litellm":
            # parser returns per-request conversations; keep boundaries intact.
            if not turns:
                continue
            for convo in turns:
                convo_turns = [
                    {"role": x.get("role"), "content": normalize_text(x.get("content", ""))}
                    for x in convo.get("turns", [])
                    if x.get("role") in ("user", "assistant", "system") and normalize_text(x.get("content", ""))
                ]
                if not convo_turns:
                    continue
                line_no = convo.get("line_no")
                source = f"{src}#L{line_no}" if line_no else src
                all_conversations.append({
                    "source": source,
                    "machine": machine,
                    "user": user,
                    "tool": tool,
                    "is_subagent": is_subagent,
                    "turns": convo_turns,
                    "num_turns": len(convo_turns),
                })
            continue

        if not turns:
            continue

        clean_turns = [
            {"role": x.get("role"), "content": normalize_text(x.get("content", ""))}
            for x in turns
            if x.get("role") in ("user", "assistant", "system") and normalize_text(x.get("content", ""))
        ]
        if not clean_turns:
            continue

        all_conversations.append({
            "source": src,
            "machine": machine,
            "user": user,
            "tool": tool,
            "is_subagent": is_subagent,
            "turns": clean_turns,
            "num_turns": len(clean_turns),
        })
    
    print(f"\nParsed {len(all_conversations)} conversations")
    
    # Raw stats by user+tool
    raw_stats = defaultdict(lambda: {"convos": 0, "turns": 0, "codes": 0})
    for c in all_conversations:
        key = f"{c['user']}/{c['tool']}"
        raw_stats[key]["convos"] += 1
        raw_stats[key]["turns"] += c["num_turns"]
        raw_stats[key]["codes"] += sum(1 for t in c["turns"] if t["role"] == "assistant" and has_code(t["content"]))
    
    print("\n─── RAW DATA ───")
    for key in sorted(raw_stats):
        s = raw_stats[key]
        print(f"  {key}: {s['convos']} convos, {s['turns']} turns, {s['codes']} code-blocks")
    
    # Quality filter
    filtered = [c for c in all_conversations if quality_filter(c["turns"])]
    print(f"\nAfter quality filter: {len(filtered)} conversations")

    # Deduplicate conversations by normalized turns to avoid training contamination.
    deduped_filtered = []
    seen = set()
    for c in filtered:
        key = hashlib.md5(
            json.dumps(c["turns"], ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        deduped_filtered.append(c)
    print(f"After dedup: {len(deduped_filtered)} conversations")
    
    # Stats by user
    by_user = defaultdict(int)
    for c in deduped_filtered:
        by_user[c["user"]] += 1
    print(f"By user: {dict(by_user)}")
    
    # Convert to Qwen3.6 ChatML
    dataset = []
    for c in deduped_filtered:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(c["turns"])
        
        # Final dedup of consecutive same-role
        deduped = []
        for m in messages:
            if deduped and deduped[-1]["role"] == m["role"]:
                deduped[-1]["content"] += "\n\n" + m["content"]
            else:
                deduped.append(m)
        
        dataset.append({
            "messages": deduped,
            "metadata": {
                "source": c["source"],
                "user": c["user"],
                "machine": c["machine"],
                "tool": c["tool"],
                "num_turns": c["num_turns"],
                "is_subagent": c["is_subagent"],
            }
        })
    
    # Save
    output_path = OUT / "posttraining_coder_dataset.jsonl"
    with open(output_path, "w") as f:
        for e in dataset:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\n{'='*50}")
    print(f"OUTPUT: {output_path} ({size_mb:.2f} MB)")
    print(f"Entries: {len(dataset)}")
    print(f"Total messages: {sum(len(e['messages']) for e in dataset)}")
    
    # Per-user detail
    detail = defaultdict(lambda: {"entries": 0, "messages": 0})
    for e in dataset:
        detail[e["metadata"]["user"]]["entries"] += 1
        detail[e["metadata"]["user"]]["messages"] += len(e["messages"])
    
    print(f"\n─── FINAL BY USER ───")
    for u, s in sorted(detail.items()):
        print(f"  {u}: {s['entries']} entries, {s['messages']} msgs (avg {s['messages']/s['entries']:.0f})")
    
    # By tool
    by_tool_final = defaultdict(int)
    for e in dataset:
        by_tool_final[e["metadata"]["tool"]] += 1
    print(f"\n─── BY TOOL ───")
    for t, c in sorted(by_tool_final.items()):
        print(f"  {t}: {c} entries")
    
    # Save stats
    stats = {
        "format": "ChatML (Qwen3.6 compatible)",
        "total_entries": len(dataset),
        "by_user": {u: dict(s) for u, s in detail.items()},
        "by_tool": dict(by_tool_final),
    }
    with open(OUT / "dataset_stats.json", "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    # Validate format
    issues = 0
    for i, e in enumerate(dataset):
        msgs = e["messages"]
        if not msgs or msgs[0]["role"] != "system":
            issues += 1
        roles = {m["role"] for m in msgs}
        if "user" not in roles or "assistant" not in roles:
            issues += 1
        for j in range(1, len(msgs)):
            if msgs[j]["role"] == msgs[j-1]["role"]:
                issues += 1
    print(f"\nFormat validation: {'PASS' if issues == 0 else f'{issues} issues found'}")


if __name__ == "__main__":
    main()
