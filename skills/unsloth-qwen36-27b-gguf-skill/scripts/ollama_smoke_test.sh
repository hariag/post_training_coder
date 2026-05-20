#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-}"
if [ -z "$MODEL" ]; then
  echo "Usage: $0 <ollama-model-name>" >&2
  exit 1
fi

command -v ollama >/dev/null || {
  echo "ERROR: ollama not found" >&2
  exit 1
}

run_prompt() {
  local prompt="$1"
  echo "=== Prompt: $prompt"
  curl -s http://localhost:11434/api/generate \
    -H 'Content-Type: application/json' \
    -d "$(python3 - <<PY
import json
print(json.dumps({
  "model": "$MODEL",
  "prompt": "$prompt",
  "stream": False,
  "options": {"temperature": 0, "num_predict": 64}
}))
PY
)" | python3 - <<'PY'
import json, sys
data = json.load(sys.stdin)
print(data.get("response", ""))
PY
}

run_prompt "1+1="
run_prompt "2+2="
run_prompt "请用一句话说明什么是 LoRA。"
run_prompt "写一个 Python 函数 add(a, b)，只输出代码。"

echo "Ollama smoke test completed for: $MODEL"
