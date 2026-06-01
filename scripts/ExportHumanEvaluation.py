"""
Human Evaluation Export — Side-by-side comparison for expert judgment.

Exports all test queries with:
- Question
- Reference answer
- Baseline (raw chunks) generated answer
- Pipeline (QA) generated answer

Generates one form per model. The evaluator picks the better answer for each question.

Usage:
    uv run python scripts/ExportHumanEvaluation.py
"""

import json
import sys
from pathlib import Path

projectRoot = Path(__file__).parent.parent
sys.path.insert(0, str(projectRoot))

EVAL_DIR = projectRoot / "data" / "evaluation"

MODELS = [
    ("gemma3:270m", "rag_evaluation_gemma3_270m_full.json", "human_evaluation_gemma3_270m.json"),
    ("llama3.2",    "rag_evaluation_llama3.2_full.json",    "human_evaluation_llama3_2.json"),
]


def exportFormForModel(modelName: str, fullResultsPath: Path, outputPath: Path) -> None:
    """Combine E1 and E4 results into a side-by-side evaluation form for a single model."""
    if not fullResultsPath.exists():
        print(f"  SKIP: {fullResultsPath.name} not found — run RunFullEvaluation.py first.")
        return

    with open(fullResultsPath, "r", encoding="utf-8") as file:
        fullResults = json.load(file)

    e1Details = fullResults["e1_details"]
    e4Details = fullResults["e4_details"]

    evaluationForm = []
    for index, (e1, e4) in enumerate(zip(e1Details, e4Details)):
        evaluationForm.append({
            "id": index + 1,
            "model": modelName,
            "question": e1["question"],
            "reference_answer": e1["reference_answer"],
            "baseline_answer": e1["generated_answer"],
            "pipeline_answer": e4["generated_answer"],
            "winner": "",
            "notes": "",
        })

    with open(outputPath, "w", encoding="utf-8") as file:
        json.dump(evaluationForm, file, indent=2, ensure_ascii=False)

    print(f"  [{modelName}] {len(evaluationForm)} questions → {outputPath.name}")


def exportForHumanEvaluation():
    """Export human evaluation forms for all models."""
    print(f"\n{'='*70}")
    print(f"HUMAN EVALUATION FORMS EXPORT")
    print(f"{'='*70}")

    for modelName, fullFileName, outputFileName in MODELS:
        exportFormForModel(
            modelName=modelName,
            fullResultsPath=EVAL_DIR / fullFileName,
            outputPath=EVAL_DIR / outputFileName,
        )

    print(f"\nInstructions:")
    print(f"  For each form, open the file and for each question set 'winner' to:")
    print(f"    'baseline' | 'pipeline' | 'tie'")
    print(f"  Optionally add 'notes' for reasoning.")
    print(f"\nFiles:")
    for _, _, outputFileName in MODELS:
        print(f"  data/evaluation/{outputFileName}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    exportForHumanEvaluation()
