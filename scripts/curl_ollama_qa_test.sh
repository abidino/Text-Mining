#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-qwen3:8b}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
CONTEXT="${1:-In Spring Boot, @Configuration marks a class as a source of bean definitions. Methods annotated with @Bean define components managed by the application context.}"

PROMPT="Given this context, generate one conceptual QA pair in JSON with fields type, question, answer. Context: $CONTEXT"

echo "Sending request to $OLLAMA_URL with model $MODEL"

curl -sS "$OLLAMA_URL/api/generate" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"prompt\":$(printf '%s' "$PROMPT" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'),\"stream\":false}" \
  | tee /dev/stderr \
  | grep -o '"response"[[:space:]]*:[[:space:]]*".*"' || true
