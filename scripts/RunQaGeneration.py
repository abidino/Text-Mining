"""
QA Generation Script — Generate QA pairs for ablation study conditions.

Generates QA pairs from chunks using the configured LLM provider.
Supports resume: if interrupted, re-run the same command and it will continue from where it left off.

Usage:
    # E3: Raw chunks → GPT-4.1 (proxy)
    QA_PROVIDER=openai QA_BASE_URL=http://your-proxy:port/v1 QA_MODEL=gpt-4.1 \
        uv run python scripts/RunQaGeneration.py --source raw --output data/processed/qa_corpus_raw_gpt4.jsonl

    # E5: Raw chunks → gemma3:270m (local ollama)
    QA_PROVIDER=ollama QA_BASE_URL=http://localhost:11434 QA_MODEL=gemma3:270m \
        uv run python scripts/RunQaGeneration.py --source raw --output data/processed/qa_corpus_raw_weak.jsonl

    # E6: Filtered chunks → gemma3:270m (local ollama)
    QA_PROVIDER=ollama QA_BASE_URL=http://localhost:11434 QA_MODEL=gemma3:270m \
        uv run python scripts/RunQaGeneration.py --source filtered --output data/processed/qa_corpus_filtered_weak.jsonl

Environment Variables:
    QA_PROVIDER  — "ollama" or "openai" (default: ollama)
    QA_BASE_URL  — LLM endpoint URL (default: http://localhost:11434)
    QA_MODEL     — Model name (default: qwen3:8b)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.infrastructure.config import PipelineConfig
from src.service.generation.QaGenerationService import QaGenerationService

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

SOURCE_PATHS = {
    "raw": DATA_DIR / "raw_chunks.json",
    "filtered": DATA_DIR / "chunks_with_topics.json",
}


def main():
    parser = argparse.ArgumentParser(description="Generate QA pairs for ablation conditions")
    parser.add_argument(
        "--source",
        choices=["raw", "filtered"],
        required=True,
        help="Source chunks: 'raw' (1709 ham chunks) or 'filtered' (1184 text-mined chunks)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSONL file path (e.g., data/processed/qa_corpus_raw_gpt4.jsonl)",
    )
    args = parser.parse_args()

    sourcePath = SOURCE_PATHS[args.source]
    outputPath = Path(args.output)

    if not sourcePath.exists():
        print(f"[ERROR] Source file not found: {sourcePath}")
        print(f"  Run the text mining pipeline first to generate this file.")
        sys.exit(1)

    outputPath.parent.mkdir(parents=True, exist_ok=True)

    config = PipelineConfig()

    print("=" * 60)
    print("QA GENERATION")
    print("=" * 60)
    print(f"  Source: {args.source} → {sourcePath}")
    print(f"  Output: {outputPath}")
    print(f"  Provider: {config.qaProvider}")
    print(f"  Model: {config.qaModel}")
    print(f"  Base URL: {config.qaBaseUrl}")
    print(f"  Timeout: {config.qaTimeout}s")
    print("=" * 60)

    qaService = QaGenerationService(config)
    result = qaService.generateCorpus(sourcePath, outputPath)

    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print(f"  Total chunks: {result['total']}")
    print(f"  Success: {result['success']}")
    print(f"  Failed: {result['failed']}")
    print(f"  Type distribution: {result['type_counts']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
