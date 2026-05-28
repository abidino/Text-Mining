"""
Aşama 4: Multi-Granularity Sentetik QA Üretimi (Ollama ile)
- Ollama qwen2.5:14b (localhost:11434)
- 4 soru tipi: Conceptual, Procedural, Diagnostic, Comparative
- Herbir chunk'tan 1 rastgele soru tipi üretilir
- JSON output guarantee ile yapılandırılmış çıktı
- Çıktı: qa_corpus.json
"""

import gc
import ijson
import json
import os
import random
import time
from pathlib import Path
from typing import Iterator, Optional

import requests


# Ollama API base URL
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.getenv("MODEL", "qwen2.5:14b")

# Question generation prompts — each with expected JSON format
QA_PROMPTS = {
    "conceptual": """Given the following technical context, generate ONE question-answer pair about the conceptual understanding of a Spring Framework component.

Context:
{context}

Generate ONLY a valid JSON object (no markdown, no explanation) with exactly these fields:
{{
  "type": "conceptual",
  "question": "What is...",
  "answer": "..."
}}

Question should start with "What is", "What are", "What does" and ask about meaning/purpose.
Answer should be 1-2 sentences explaining the concept.
Output only the JSON object.""",

    "procedural": """Given the following technical context, generate ONE question-answer pair about the procedural aspect (how to do something) in Spring Framework.

Context:
{context}

Generate ONLY a valid JSON object (no markdown, no explanation) with exactly these fields:
{{
  "type": "procedural",
  "question": "How do you...",
  "answer": "..."
}}

Question should start with "How do you", "How can you", "How to" and ask about steps/implementation.
Answer should explain the steps (2-3 sentences).
Output only the JSON object.""",

    "diagnostic": """Given the following technical context, generate ONE question-answer pair about diagnosing/troubleshooting a Spring Framework issue.

Context:
{context}

Generate ONLY a valid JSON object (no markdown, no explanation) with exactly these fields:
{{
  "type": "diagnostic",
  "question": "Why does...",
  "answer": "..."
}}

Question should start with "Why does", "Why would", "What causes" and ask about error causes/issues.
Answer should explain the cause and solution (2-3 sentences).
Output only the JSON object.""",

    "comparative": """Given the following technical context, generate ONE question-answer pair about comparing two approaches or components in Spring Framework.

Context:
{context}

Generate ONLY a valid JSON object (no markdown, no explanation) with exactly these fields:
{{
  "type": "comparative",
  "question": "When should you...",
  "answer": "..."
}}

Question should start with "When should", "Which should", "What is the difference between" and compare options.
Answer should explain the differences/tradeoffs (2-3 sentences).
Output only the JSON object.""",
}


def call_ollama(prompt: str, temperature: float = 0.7, timeout: int = 120, max_retries: int = 3) -> Optional[str]:
    """Call Ollama API with retry and exponential backoff."""
    for attempt in range(max_retries):
        try:
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": temperature,
                },
                timeout=timeout
            )
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except requests.exceptions.RequestException as e:
            wait = 2 ** attempt * 5  # 5s, 10s, 20s
            print(f"    [ERROR] Ollama call failed (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                print(f"    [RETRY] Waiting {wait}s before retry...")
                time.sleep(wait)
    return None


def parse_qa_response(response: str) -> Optional[dict]:
    """Parse JSON response from Ollama."""
    try:
        # Try to extract JSON from response (in case of extra text)
        start = response.find('{')
        end = response.rfind('}') + 1
        if start != -1 and end > start:
            json_str = response[start:end]
            return json.loads(json_str)
    except (json.JSONDecodeError, ValueError) as e:
        pass
    return None


def generate_qa_pair(chunk: dict) -> Optional[dict]:
    """Generate a single QA pair from a chunk."""
    context = chunk["text"]
    
    # Random question type
    qa_type = random.choice(list(QA_PROMPTS.keys()))
    prompt = QA_PROMPTS[qa_type].format(context=context)
    
    # Call Ollama
    response = call_ollama(prompt, temperature=0.7)
    
    if not response:
        return None
    
    # Parse response
    qa_pair = parse_qa_response(response)
    
    if not qa_pair:
        return None
    
    # Validate
    if "question" not in qa_pair or "answer" not in qa_pair:
        return None
    
    # Add metadata
    qa_pair["chunk_id"] = chunk["id"]
    qa_pair["source_file"] = chunk["source_file"]
    qa_pair["source_project"] = chunk["source_project"]
    qa_pair["topic_id"] = chunk.get("topic_id", -1)
    qa_pair["topic_keywords"] = chunk.get("topic_keywords", [])
    
    return qa_pair


def stream_chunks(input_path: Path) -> Iterator[dict]:
    """Stream chunks one-by-one from disk — never loads full list into RAM."""
    with open(input_path, 'rb') as f:
        for chunk in ijson.items(f, 'item'):
            yield chunk


def count_chunks(input_path: Path) -> int:
    """Count items without loading all into RAM."""
    total = 0
    with open(input_path, 'rb') as f:
        for _ in ijson.items(f, 'item'):
            total += 1
    return total


def load_completed_chunk_ids(output_path: Path) -> set:
    """Load chunk IDs already processed from existing output file."""
    completed = set()
    if output_path.exists():
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "chunk_id" in obj:
                        completed.add(obj["chunk_id"])
                except json.JSONDecodeError:
                    continue
    return completed


def generate_qa_corpus_streaming(input_path: Path, output_path: Path) -> dict:
    """Stream chunks from disk, write each QA pair immediately. Supports resume."""
    total = count_chunks(input_path)

    # Resume: load already-processed chunk IDs
    completed_ids = load_completed_chunk_ids(output_path)
    already_done = len(completed_ids)

    if already_done > 0:
        print(f"\n[RESUME] Found {already_done} already-processed chunks. Skipping them.")

    remaining = total - already_done
    print(f"\nGenerating QA pairs: {remaining} remaining out of {total} total chunks...")

    success_count = already_done
    failed_count = 0
    type_counts: dict[str, int] = {}
    processed_in_session = 0

    # Open output in APPEND mode for resume support
    with open(output_path, 'a', encoding='utf-8') as out_f:
        for i, chunk in enumerate(stream_chunks(input_path)):
            # Skip already-processed chunks
            if chunk["id"] in completed_ids:
                continue

            processed_in_session += 1
            qa_pair = generate_qa_pair(chunk)

            if qa_pair:
                out_f.write(json.dumps(qa_pair, ensure_ascii=False) + '\n')
                out_f.flush()
                success_count += 1
                status = '✓'
                type_counts[qa_pair.get('type', 'unknown')] = type_counts.get(qa_pair.get('type', 'unknown'), 0) + 1
            else:
                failed_count += 1
                status = '✗'

            del chunk
            if 'qa_pair' in dir():
                del qa_pair

            if processed_in_session % 10 == 0:
                rate = success_count / (already_done + processed_in_session) * 100
                print(f"  [{already_done + processed_in_session:>4d}/{total}] {status} | Success: {rate:.1f}% | Written: {success_count}")

            time.sleep(0.2)

    gc.collect()
    print(f"\nSession complete: {success_count - already_done} new written, {failed_count} failed")
    print(f"Total in corpus: {success_count} QA pairs")
    return {"total": total, "success": success_count, "failed": failed_count, "type_counts": type_counts}


def main():
    project_root = Path(__file__).parent.parent
    input_path = project_root / "data" / "processed" / "chunks_with_topics.json"
    output_path = project_root / "data" / "processed" / "qa_corpus.jsonl"

    print(f"Input:  {input_path}")
    print(f"Output: {output_path} (JSONL — one QA pair per line)")

    # Test Ollama connection — no chunks loaded yet
    print(f"\nTesting Ollama connection ({MODEL})...")
    test_response = call_ollama("Say 'OK' only.", timeout=60)
    if not test_response:
        print("ERROR: Cannot connect to Ollama. Make sure Ollama is running: ollama serve")
        return
    print("✓ Ollama is responsive")

    # Stream + generate + write — no full list in RAM
    stats = generate_qa_corpus_streaming(input_path, output_path)

    # Statistics (read from counters, not from RAM)
    print(f"\n{'='*60}")
    print(f"QA Corpus Generation Results")
    print(f"{'='*60}")
    print(f"Chunks processed : {stats['total']}")
    print(f"QA pairs written : {stats['success']}")
    print(f"Failed           : {stats['failed']}")
    print(f"Success rate     : {stats['success'] / stats['total'] * 100:.1f}%")

    print(f"\nQA type distribution:")
    for qa_type, count in sorted(stats['type_counts'].items()):
        print(f"  {qa_type:15s}: {count:>4d} ({count/stats['success']*100:.1f}%)")

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
