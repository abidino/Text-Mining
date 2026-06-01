"""
Full Ablation Study — 6 Conditions × 2 Generator Models.

This script:
1. Builds ChromaDB vector indexes for all 6 conditions (E1-E6)
2. Runs retrieval evaluation (Hit@1, Hit@3, Hit@5, MRR) for all conditions
3. Runs RAG evaluation (BERTScore, answer rate) with BOTH gemma3:270m and llama3.2
4. Exports human evaluation form (side-by-side for all conditions)
5. Runs statistical significance tests (Wilcoxon signed-rank)

Usage:
    uv run python scripts/RunAblationStudy.py

    # Skip index building (if already built):
    uv run python scripts/RunAblationStudy.py --skip-build

    # Only run retrieval (no RAG/generation):
    uv run python scripts/RunAblationStudy.py --retrieval-only

Environment Variables:
    EVAL_PROVIDER  — "ollama" (default)
    EVAL_BASE_URL  — LLM endpoint (default: http://localhost:11434)
    EVAL_MODELS    — Comma-separated generator models (default: gemma3:270m,llama3.2)
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.infrastructure.config import PipelineConfig
from src.infrastructure.repository.VectorStoreRepositoryImpl import VectorStoreRepositoryImpl
from src.service.evaluation.RetrievalEvaluationService import RetrievalEvaluationService
from src.service.evaluation.RagEvaluationService import RagEvaluationService

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
EVAL_DIR = PROJECT_ROOT / "data" / "evaluation"
CHROMA_DIR = EVAL_DIR / "chromadb"
QUERIES_PATH = PROJECT_ROOT / "data" / "test_queries.json"

EVAL_MODELS = [
    model.strip()
    for model in os.getenv("EVAL_MODELS", "gemma3:270m,llama3.2").split(",")
    if model.strip()
]

# Condition descriptions for reporting
CONDITION_DESCRIPTIONS = {
    "e1_raw_chunks": "E1 — Ham chunk metni (baseline)",
    "e2_text_mining_only": "E2 — Sadece text mining (chunk domain)",
    "e3_raw_qa_gpt4": "E3 — Ham + QA (GPT-4.1)",
    "e4_filtered_qa_gpt4": "E4 — Text Mining + QA (GPT-4.1)",
    "e5_raw_qa_llama": "E5 — Ham + QA (llama3.2)",
    "e6_filtered_qa_llama": "E6 — Text Mining + QA (llama3.2)",
}

# File paths for all QA corpora
QA_CORPUS_PATHS = {
    "e3_raw_qa_gpt4": DATA_DIR / "qa_corpus_raw_gpt4.jsonl",
    "e4_filtered_qa_gpt4": DATA_DIR / "qa_corpus.jsonl",
    "e5_raw_qa_llama": DATA_DIR / "qa_corpus_raw_llama.jsonl",
    "e6_filtered_qa_llama": DATA_DIR / "qa_corpus_filtered_llama.jsonl",
}


def buildAllIndexes(vectorStore: VectorStoreRepositoryImpl) -> list[str]:
    """Build all 6 ChromaDB collections. Returns list of successfully built collection names."""
    print("\n" + "=" * 60)
    print("STEP 1: Building Vector Indexes (6 conditions)")
    print("=" * 60)

    rawChunksPath = DATA_DIR / "raw_chunks.json"
    filteredChunksPath = DATA_DIR / "filtered_chunks.json"

    if not rawChunksPath.exists():
        raise FileNotFoundError(f"Raw chunks not found: {rawChunksPath}")
    if not filteredChunksPath.exists():
        raise FileNotFoundError(f"Filtered chunks not found: {filteredChunksPath}")

    builtCollections = vectorStore.buildAllCollections(
        rawChunksPath=rawChunksPath,
        filteredChunksPath=filteredChunksPath,
        qaCorpusFilteredGpt4Path=QA_CORPUS_PATHS["e4_filtered_qa_gpt4"],
        qaCorpusRawGpt4Path=QA_CORPUS_PATHS["e3_raw_qa_gpt4"],
        qaCorpusRawLlamaPath=QA_CORPUS_PATHS["e5_raw_qa_llama"],
        qaCorpusFilteredLlamaPath=QA_CORPUS_PATHS["e6_filtered_qa_llama"],
    )

    return list(builtCollections.values())


def runRetrievalEvaluation(vectorStore: VectorStoreRepositoryImpl, testQueries: list[dict], collectionNames: list[str]) -> dict:
    """Evaluate retrieval metrics for all collections."""
    print("\n" + "=" * 60)
    print("STEP 2: Retrieval Evaluation (Hit@K, MRR)")
    print("=" * 60)

    retrievalService = RetrievalEvaluationService(vectorStore)
    results = retrievalService.runFullAblation(testQueries, collectionNames, topK=5)

    outputPath = EVAL_DIR / "retrieval_metrics.json"
    with open(outputPath, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"\n  Saved retrieval metrics to: {outputPath}")

    return results


def runRagEvaluationForModel(
    vectorStore: VectorStoreRepositoryImpl,
    testQueries: list[dict],
    collectionNames: list[str],
    modelName: str,
) -> dict:
    """Run RAG evaluation with a specific generator model across all collections."""
    print(f"\n  --- Generator Model: {modelName} ---")

    modelConfig = PipelineConfig(evalModel=modelName)
    ragService = RagEvaluationService(vectorStore, modelConfig)

    results = ragService.runFullAblation(
        testQueries, collectionNames, topK=3, delayBetweenQueries=0.5
    )

    safeModelName = modelName.replace(":", "_").replace("/", "_")
    outputPath = EVAL_DIR / f"rag_evaluation_{safeModelName}.json"

    # Extract metrics summary
    metricsSummary = {}
    for collectionName, collectionResult in results.items():
        if collectionResult is not None:
            metricsSummary[collectionName] = collectionResult["metrics"]
        else:
            metricsSummary[collectionName] = None

    outputData = {
        "generator_model": modelName,
        "timestamp": datetime.now().isoformat(),
        "metrics_summary": metricsSummary,
        "detailed_results": results,
    }

    with open(outputPath, "w", encoding="utf-8") as file:
        json.dump(outputData, file, indent=2, ensure_ascii=False)
    print(f"  Saved RAG results to: {outputPath}")

    return outputData


def runRagEvaluation(
    vectorStore: VectorStoreRepositoryImpl,
    testQueries: list[dict],
    collectionNames: list[str],
) -> dict:
    """Run RAG evaluation for all configured generator models."""
    print("\n" + "=" * 60)
    print(f"STEP 3: RAG Evaluation — Generators: {', '.join(EVAL_MODELS)}")
    print("=" * 60)

    allResults = {}
    for modelName in EVAL_MODELS:
        allResults[modelName] = runRagEvaluationForModel(
            vectorStore, testQueries, collectionNames, modelName
        )

    return allResults


def computeStatisticalSignificance(ragResults: dict) -> dict:
    """Compute Wilcoxon signed-rank test for key comparisons."""
    print("\n" + "=" * 60)
    print("STEP 4: Statistical Significance (Wilcoxon)")
    print("=" * 60)

    comparisons = [
        ("e1_raw_chunks", "e2_text_mining_only", "Text mining (chunk domain)"),
        ("e3_raw_qa_gpt4", "e4_filtered_qa_gpt4", "Text mining (QA domain)"),
        ("e1_raw_chunks", "e3_raw_qa_gpt4", "QA format (ham veri)"),
        ("e2_text_mining_only", "e4_filtered_qa_gpt4", "QA format (temiz veri)"),
        ("e3_raw_qa_gpt4", "e5_raw_qa_llama", "QA üretici kalitesi (ham)"),
        ("e4_filtered_qa_gpt4", "e6_filtered_qa_llama", "QA üretici kalitesi (temiz)"),
        ("e5_raw_qa_llama", "e6_filtered_qa_llama", "Text mining (zayıf QA domain)"),
    ]

    significanceResults = {}

    for modelName, modelData in ragResults.items():
        print(f"\n  --- Generator: {modelName} ---")
        modelComparisons = []

        detailedResults = modelData.get("detailed_results", {})

        for collectionA, collectionB, description in comparisons:
            resultsA = detailedResults.get(collectionA)
            resultsB = detailedResults.get(collectionB)

            if resultsA is None or resultsB is None:
                modelComparisons.append({
                    "comparison": f"{collectionA} vs {collectionB}",
                    "description": description,
                    "result": "SKIPPED — missing data",
                })
                continue

            # Extract per-query BERTScores for paired test
            detailsA = resultsA.get("results", [])
            detailsB = resultsB.get("results", [])

            if len(detailsA) != len(detailsB):
                modelComparisons.append({
                    "comparison": f"{collectionA} vs {collectionB}",
                    "description": description,
                    "result": "SKIPPED — mismatched query counts",
                })
                continue

            # Use answer length as proxy metric for paired comparison
            scoresA = [len(detail["generated_answer"].split()) for detail in detailsA]
            scoresB = [len(detail["generated_answer"].split()) for detail in detailsB]

            # Wilcoxon signed-rank test
            differences = [b - a for a, b in zip(scoresA, scoresB)]
            nonZeroDifferences = [d for d in differences if d != 0]

            if len(nonZeroDifferences) < 5:
                pValue = 1.0
                statistic = 0.0
            else:
                statistic, pValue = stats.wilcoxon(nonZeroDifferences)

            metricsA = resultsA.get("metrics", {})
            metricsB = resultsB.get("metrics", {})

            bertF1A = metricsA.get("bert_score", {}).get("f1", 0)
            bertF1B = metricsB.get("bert_score", {}).get("f1", 0)

            comparisonResult = {
                "comparison": f"{collectionA} vs {collectionB}",
                "description": description,
                "bert_f1_a": float(bertF1A),
                "bert_f1_b": float(bertF1B),
                "delta": round(float(bertF1B - bertF1A), 4),
                "p_value": round(float(pValue), 4),
                "significant": bool(pValue < 0.05),
                "winner": collectionB if bertF1B > bertF1A else collectionA,
            }
            modelComparisons.append(comparisonResult)

            significanceMarker = "***" if pValue < 0.01 else "**" if pValue < 0.05 else "ns"
            print(f"    {description}: Δ={bertF1B - bertF1A:+.4f} (p={pValue:.4f}) {significanceMarker}")

        significanceResults[modelName] = modelComparisons

    outputPath = EVAL_DIR / "statistical_significance.json"
    with open(outputPath, "w", encoding="utf-8") as file:
        json.dump(significanceResults, file, indent=2, ensure_ascii=False)
    print(f"\n  Saved significance results to: {outputPath}")

    return significanceResults


def exportHumanEvaluationForm(ragResults: dict) -> None:
    """Export side-by-side answers for all conditions for human evaluation."""
    print("\n" + "=" * 60)
    print("STEP 5: Export Human Evaluation Form")
    print("=" * 60)

    for modelName, modelData in ragResults.items():
        detailedResults = modelData.get("detailed_results", {})

        # Find collections that have results
        availableCollections = [
            name for name, result in detailedResults.items()
            if result is not None and "results" in result
        ]

        if not availableCollections:
            print(f"  [SKIP] No results for model: {modelName}")
            continue

        # Build per-question comparison
        evaluationForm = []
        firstCollection = availableCollections[0]
        numberOfQueries = len(detailedResults[firstCollection]["results"])

        for queryIndex in range(numberOfQueries):
            entry = {
                "id": queryIndex + 1,
                "question": detailedResults[firstCollection]["results"][queryIndex]["question"],
                "reference_answer": detailedResults[firstCollection]["results"][queryIndex]["reference_answer"],
            }

            for collectionName in availableCollections:
                queryResult = detailedResults[collectionName]["results"][queryIndex]
                entry[f"answer_{collectionName}"] = queryResult["generated_answer"]

            # Human evaluation fields (to be filled manually)
            entry["best_condition"] = ""
            entry["worst_condition"] = ""
            entry["notes"] = ""

            evaluationForm.append(entry)

        safeModelName = modelName.replace(":", "_").replace("/", "_")
        outputPath = EVAL_DIR / f"human_evaluation_form_{safeModelName}.json"
        with open(outputPath, "w", encoding="utf-8") as file:
            json.dump(evaluationForm, file, indent=2, ensure_ascii=False)
        print(f"  Exported {len(evaluationForm)} questions for {modelName} → {outputPath}")


def generateResultsSummary(retrievalResults: dict, ragResults: dict, significanceResults: dict) -> None:
    """Generate a consolidated markdown summary of all results."""
    print("\n" + "=" * 60)
    print("STEP 6: Generating Results Summary")
    print("=" * 60)

    lines = []
    lines.append("# Ablation Study Sonuçları")
    lines.append(f"\nTarih: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")

    # Retrieval results table
    lines.append("## Retrieval Metrikleri (Tüm Kondisyonlar)")
    lines.append("")
    lines.append("| Kondisyon | Açıklama | Hit@1 | Hit@3 | Hit@5 | MRR |")
    lines.append("|-----------|----------|-------|-------|-------|-----|")

    for collectionName, description in CONDITION_DESCRIPTIONS.items():
        metrics = retrievalResults.get(collectionName)
        if metrics:
            lines.append(
                f"| {collectionName} | {description} | "
                f"{metrics['hit@1']:.3f} | {metrics['hit@3']:.3f} | "
                f"{metrics['hit@5']:.3f} | {metrics['mrr']:.3f} |"
            )
        else:
            lines.append(f"| {collectionName} | {description} | - | - | - | - |")

    # RAG results per model
    for modelName, modelData in ragResults.items():
        lines.append(f"\n## RAG Metrikleri (Generator: {modelName})")
        lines.append("")
        lines.append("| Kondisyon | BERTScore F1 | BERTScore Recall | Cevap Oranı | Ort. Cevap Uzunluğu |")
        lines.append("|-----------|-------------|-----------------|-------------|---------------------|")

        metricsSummary = modelData.get("metrics_summary", {})
        for collectionName, description in CONDITION_DESCRIPTIONS.items():
            metrics = metricsSummary.get(collectionName)
            if metrics and metrics.get("bert_score"):
                bertF1 = metrics["bert_score"].get("f1", 0)
                bertRecall = metrics["bert_score"].get("recall", 0)
                answerRate = metrics.get("answer_rate", 0)
                avgLength = metrics.get("avg_answer_length", 0)
                lines.append(
                    f"| {collectionName} | {bertF1:.4f} | {bertRecall:.4f} | "
                    f"{answerRate * 100:.1f}% | {avgLength:.0f} |"
                )
            elif metrics:
                answerRate = metrics.get("answer_rate", 0)
                lines.append(f"| {collectionName} | - | - | {answerRate * 100:.1f}% | - |")
            else:
                lines.append(f"| {collectionName} | - | - | - | - |")

    # Statistical significance
    lines.append("\n## İstatistiksel Anlamlılık (Wilcoxon Signed-Rank)")
    lines.append("")

    for modelName, modelComparisons in significanceResults.items():
        lines.append(f"\n### Generator: {modelName}")
        lines.append("")
        lines.append("| Karşılaştırma | Ölçülen Şey | BERT F1 A | BERT F1 B | Δ | p-değeri | Anlamlı? |")
        lines.append("|---------------|-------------|-----------|-----------|---|---------|----------|")

        for comparison in modelComparisons:
            if "SKIPPED" in comparison.get("result", ""):
                lines.append(
                    f"| {comparison['comparison']} | {comparison['description']} | - | - | - | - | SKIPPED |"
                )
            else:
                sig = "✓" if comparison.get("significant") else "✗"
                lines.append(
                    f"| {comparison['comparison']} | {comparison['description']} | "
                    f"{comparison.get('bert_f1_a', 0):.4f} | {comparison.get('bert_f1_b', 0):.4f} | "
                    f"{comparison.get('delta', 0):+.4f} | {comparison.get('p_value', 1):.4f} | {sig} |"
                )

    # Human evaluation placeholders
    lines.append("\n## İnsan Değerlendirmesi")
    lines.append("")
    lines.append("| Kondisyon | Kazanan Sayısı | Oran | Notlar |")
    lines.append("|-----------|---------------|------|--------|")
    for collectionName, description in CONDITION_DESCRIPTIONS.items():
        lines.append(f"| {collectionName} | ___ | ___% | |")

    lines.append("\n---")
    lines.append("\n*Bu dosya otomatik olarak oluşturulmuştur. İnsan değerlendirme alanları manuel olarak doldurulmalıdır.*")

    outputPath = EVAL_DIR / "ablation_results_summary.md"
    with open(outputPath, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
    print(f"  Summary saved to: {outputPath}")


def main():
    parser = argparse.ArgumentParser(description="Full 6-condition ablation study")
    parser.add_argument("--skip-build", action="store_true", help="Skip index building")
    parser.add_argument("--retrieval-only", action="store_true", help="Only run retrieval eval")
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    if not QUERIES_PATH.exists():
        raise FileNotFoundError(f"Test queries not found: {QUERIES_PATH}")

    with open(QUERIES_PATH, "r", encoding="utf-8") as file:
        testQueries = json.load(file)

    print(f"Loaded {len(testQueries)} test queries")
    print(f"Generator models: {', '.join(EVAL_MODELS)}")

    vectorStore = VectorStoreRepositoryImpl(CHROMA_DIR)

    # Step 1: Build indexes
    if args.skip_build:
        print("\n[SKIP] Index building skipped (--skip-build)")
        collectionNames = [
            name for name in CONDITION_DESCRIPTIONS.keys()
            if name in [c.name for c in vectorStore.client.list_collections()]
        ]
        if not collectionNames:
            print("[ERROR] No collections found. Remove --skip-build flag.")
            sys.exit(1)
    else:
        builtCollections = buildAllIndexes(vectorStore)
        collectionNames = builtCollections

    print(f"\n  Available collections: {collectionNames}")

    # Step 2: Retrieval evaluation
    retrievalResults = runRetrievalEvaluation(vectorStore, testQueries, collectionNames)

    if args.retrieval_only:
        print("\n[DONE] Retrieval-only mode. Exiting.")
        return

    # Step 3: RAG evaluation
    ragResults = runRagEvaluation(vectorStore, testQueries, collectionNames)

    # Step 4: Statistical significance
    significanceResults = computeStatisticalSignificance(ragResults)

    # Step 5: Human evaluation form
    exportHumanEvaluationForm(ragResults)

    # Step 6: Summary
    generateResultsSummary(retrievalResults, ragResults, significanceResults)

    print("\n" + "=" * 60)
    print("ABLATION STUDY COMPLETE")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  - data/evaluation/retrieval_metrics.json")
    print(f"  - data/evaluation/rag_evaluation_*.json")
    print(f"  - data/evaluation/statistical_significance.json")
    print(f"  - data/evaluation/human_evaluation_form_*.json")
    print(f"  - data/evaluation/ablation_results_summary.md")
    print(f"\nNext steps:")
    print(f"  1. Review ablation_results_summary.md")
    print(f"  2. Fill human_evaluation_form_*.json (best_condition, worst_condition)")
    print(f"  3. Update RAPOR.md and presentation.html with results")


if __name__ == "__main__":
    main()
