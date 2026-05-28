#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export MODEL="${MODEL:-qwen3:8b}"
export OLLAMA_BASE_URL="${OLLAMA_URL:-http://localhost:11434}"
INPUT_FILE="${INPUT_FILE:-data/processed/chunks_with_topics.json}"
LOG_DIR="${LOG_DIR:-logs}"

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/qa_generation_$(date +%Y%m%d_%H%M%S).log"

echo "[1/4] Ollama health check: $OLLAMA_BASE_URL"
curl -fsS "$OLLAMA_BASE_URL/api/tags" > /dev/null
echo "      OK"

echo "[2/4] Model test: $MODEL"
curl -fsS --max-time 60 "$OLLAMA_BASE_URL/api/generate" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"Say OK only.\",\"stream\":false}" \
  > /dev/null
echo "      OK"

echo "[3/4] Input check: $INPUT_FILE"
if [[ ! -f "$INPUT_FILE" ]]; then
  echo "ERROR: input file not found: $INPUT_FILE"
  exit 1
fi
echo "      OK"

echo "[4/4] QA generation starting..."
echo "      Log file: $LOG_FILE"

# -u gives unbuffered stdout so progress lines are visible live.
uv run python -u src/qa_generation.py 2>&1 | tee "$LOG_FILE"

echo
echo "Done. Output file: data/processed/qa_corpus.jsonl"
echo "Log saved: $LOG_FILE"
