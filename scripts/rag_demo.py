"""
Interactive RAG Demo — Aynı soruyu hem E1 (ham) hem E4 (pipeline) ile sor, cevapları karşılaştır.

Kullanım:
    uv run python scripts/rag_demo.py
    
    Soru yaz → her iki sistemden cevap al → yan yana gör
    'q' veya 'quit' yazarak çık
"""

import json
import os
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.vector_store import VectorStoreBuilder
from src.evaluation.rag_evaluator import RagEvaluator

EVAL_DIR = Path("data/evaluation")
CHROMA_DIR = EVAL_DIR / "chromadb"

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.getenv("MODEL", "gemma3:270m")


def wrap(text, width=80, indent="    "):
    lines = text.split("\n")
    wrapped = []
    for line in lines:
        if line.strip():
            wrapped.append(textwrap.fill(line, width=width, initial_indent=indent, subsequent_indent=indent))
        else:
            wrapped.append("")
    return "\n".join(wrapped)


def main():
    print("=" * 70)
    print("  RAG DEMO — E1 (Ham Veri) vs E4 (Pipeline Çıktısı)")
    print("=" * 70)
    print(f"  Generator: {MODEL}")
    print(f"  Ollama: {OLLAMA_URL}")
    print(f"  Çıkmak için 'q' yaz")
    print("=" * 70)

    store = VectorStoreBuilder(CHROMA_DIR)
    evaluator = RagEvaluator(
        store=store,
        ollama_url=OLLAMA_URL,
        generator_model=MODEL,
        timeout=120,
    )

    while True:
        print()
        question = input("  Sorunuz: ").strip()

        if not question or question.lower() in ("q", "quit", "exit", "çık"):
            print("\n  Görüşürüz!")
            break

        # --- E1: Raw chunks ---
        print("\n  ⏳ E1 (ham veri) yanıtlıyor...")
        e1_context = evaluator._retrieve_context("e1_raw_chunks", question, k=3)
        e1_answer = evaluator._generate_answer(question, e1_context)

        # --- E4: QA pipeline ---
        print("  ⏳ E4 (pipeline) yanıtlıyor...")
        e4_context = evaluator._retrieve_context("e4_qa_pipeline", question, k=3)
        e4_answer = evaluator._generate_answer(question, e4_context)

        # --- Show results ---
        print("\n" + "─" * 70)
        print("  📋 E1 — HAM VERİ (filtresiz, raw chunks)")
        print("─" * 70)
        print(wrap(e1_answer))

        print("\n" + "─" * 70)
        print("  ✅ E4 — PİPELINE ÇIKTISI (NER + filtre + topic + QA)")
        print("─" * 70)
        print(wrap(e4_answer))

        print("\n" + "─" * 70)
        print("  📊 Context Karşılaştırma:")
        print(f"    E1 context uzunluğu: {len(e1_context)} karakter")
        print(f"    E4 context uzunluğu: {len(e4_context)} karakter")
        print("─" * 70)


if __name__ == "__main__":
    main()
