"""
NER Precision/Recall Evaluation — Mini Sample (10 Chunks)

This script:
1. Randomly samples 10 chunks from enriched data
2. Runs NER on them
3. Outputs entities for manual verification
4. After manual annotation, computes precision/recall

Usage:
    uv run python scripts/NerPrecisionRecallEvaluation.py sample    # Generate sample for annotation
    uv run python scripts/NerPrecisionRecallEvaluation.py compute   # Compute metrics after annotation
"""

import json
import random
import sys
from pathlib import Path

projectRoot = Path(__file__).parent.parent
sys.path.insert(0, str(projectRoot))

from src.infrastructure.config import PipelineConfig
from src.service.enrichment.NerEnrichmentService import NerEnrichmentService

SAMPLE_SIZE = 10
RANDOM_SEED = 42
OUTPUT_PATH = projectRoot / "data" / "evaluation" / "ner_precision_recall_sample.json"
ANNOTATED_PATH = projectRoot / "data" / "evaluation" / "ner_precision_recall_annotated.json"


def generateSample():
    """Sample 10 random chunks, run NER, save for manual annotation."""
    chunksPath = projectRoot / "data" / "processed" / "chunks_with_entities.json"
    with open(chunksPath, "r", encoding="utf-8") as file:
        allChunks = json.load(file)

    random.seed(RANDOM_SEED)
    sampledChunks = random.sample(allChunks, min(SAMPLE_SIZE, len(allChunks)))

    config = PipelineConfig()
    nerService = NerEnrichmentService(config)

    evaluationData = []
    for chunk in sampledChunks:
        entities = nerService.extractEntities(chunk["text"])
        evaluationData.append({
            "chunk_id": chunk["id"],
            "text": chunk["text"],
            "predicted_entities": entities,
            "manual_correct_entities": [],
            "manual_notes": ""
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(evaluationData, file, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"NER PRECISION/RECALL — SAMPLE GENERATED")
    print(f"{'='*70}")
    print(f"  Sampled chunks: {len(evaluationData)}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"\nInstructions:")
    print(f"  1. Open {OUTPUT_PATH}")
    print(f"  2. For each chunk, review the text and predicted_entities")
    print(f"  3. In 'manual_correct_entities', list the entities YOU would annotate")
    print(f"     Format: [{{'text': '...', 'label': '...'}}]")
    print(f"  4. Run: uv run python scripts/NerPrecisionRecallEvaluation.py compute")
    print(f"{'='*70}\n")

    for index, item in enumerate(evaluationData):
        print(f"\n--- Chunk {index + 1}/{SAMPLE_SIZE}: {item['chunk_id']} ---")
        print(f"Text (first 300 chars): {item['text'][:300]}...")
        print(f"Predicted entities ({len(item['predicted_entities'])}):")
        for entity in item["predicted_entities"]:
            print(f"  - [{entity['label']}] \"{entity['text']}\"")


def computeMetrics():
    """Compute precision/recall from annotated file."""
    if not ANNOTATED_PATH.exists():
        print(f"ERROR: Annotated file not found at {ANNOTATED_PATH}")
        print(f"Please annotate {OUTPUT_PATH} and save as {ANNOTATED_PATH}")
        sys.exit(1)

    with open(ANNOTATED_PATH, "r", encoding="utf-8") as file:
        annotatedData = json.load(file)

    totalTruePositives = 0
    totalFalsePositives = 0
    totalFalseNegatives = 0

    for item in annotatedData:
        predictedSet = set(
            (entity["text"].lower(), entity["label"])
            for entity in item["predicted_entities"]
        )
        manualSet = set(
            (entity["text"].lower(), entity["label"])
            for entity in item.get("manual_correct_entities", [])
        )

        truePositives = predictedSet & manualSet
        falsePositives = predictedSet - manualSet
        falseNegatives = manualSet - predictedSet

        totalTruePositives += len(truePositives)
        totalFalsePositives += len(falsePositives)
        totalFalseNegatives += len(falseNegatives)

    precision = totalTruePositives / (totalTruePositives + totalFalsePositives) if (totalTruePositives + totalFalsePositives) > 0 else 0
    recall = totalTruePositives / (totalTruePositives + totalFalseNegatives) if (totalTruePositives + totalFalseNegatives) > 0 else 0
    f1Score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n{'='*70}")
    print(f"NER PRECISION/RECALL RESULTS")
    print(f"{'='*70}")
    print(f"  Sample size: {len(annotatedData)} chunks")
    print(f"  True Positives: {totalTruePositives}")
    print(f"  False Positives: {totalFalsePositives}")
    print(f"  False Negatives: {totalFalseNegatives}")
    print(f"  ---")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1 Score: {f1Score:.4f}")
    print(f"{'='*70}\n")

    resultsPath = projectRoot / "data" / "evaluation" / "ner_precision_recall_results.json"
    results = {
        "sample_size": len(annotatedData),
        "true_positives": totalTruePositives,
        "false_positives": totalFalsePositives,
        "false_negatives": totalFalseNegatives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1Score, 4),
    }
    with open(resultsPath, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Results saved to: {resultsPath}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python scripts/NerPrecisionRecallEvaluation.py [sample|compute]")
        sys.exit(1)

    command = sys.argv[1]
    if command == "sample":
        generateSample()
    elif command == "compute":
        computeMetrics()
    else:
        print(f"Unknown command: {command}. Use 'sample' or 'compute'.")
        sys.exit(1)
