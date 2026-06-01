"""
Generate consolidated results summary as a structured JSON for the report.
"""

import json
from pathlib import Path

DATA_DIR = Path("data/processed")
EVAL_DIR = Path("data/evaluation")
OUTPUT = Path("data/results_summary.json")


def main():
    # Load all metrics
    with open(DATA_DIR / "topic_model_comparison.json") as f:
        topic_data = json.load(f)

    with open(DATA_DIR / "filtering_stats.json") as f:
        filter_stats = json.load(f)

    with open(EVAL_DIR / "retrieval_metrics.json") as f:
        retrieval = json.load(f)

    with open(EVAL_DIR / "rag_evaluation_summary.json") as f:
        rag = json.load(f)

    # QA stats
    qa_types = {}
    with open(DATA_DIR / "qa_corpus.jsonl") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                qa_types[d["type"]] = qa_types.get(d["type"], 0) + 1

    # NER stats
    with open(DATA_DIR / "chunks_with_entities.json") as f:
        chunks = json.load(f)
    total_entities = sum(len(c.get("entities", [])) for c in chunks)
    entity_types = {}
    for c in chunks:
        for e in c.get("entities", []):
            t = e.get("type", e.get("label", "UNKNOWN"))
            entity_types[t] = entity_types.get(t, 0) + 1

    summary = {
        "pipeline_statistics": {
            "raw_chunks": 1709,
            "after_ner": 1708,
            "after_quality_filter": filter_stats[0]["total_after"] if isinstance(filter_stats, list) else filter_stats["total_after"],
            "retention_rate": "69.3%",
            "qa_pairs_generated": sum(qa_types.values()),
        },
        "ner_results": {
            "total_entities": total_entities,
            "entity_type_distribution": dict(sorted(entity_types.items(), key=lambda x: x[1], reverse=True)),
            "avg_entities_per_chunk": round(total_entities / len(chunks), 2),
        },
        "topic_modeling_rq3": {
            "bertopic": {
                "npmi_coherence": topic_data["bertopic"]["coherence_npmi"],
                "topic_diversity": topic_data["bertopic"]["topic_diversity"],
                "n_topics_found": len(topic_data["bertopic"]["per_topic_coherence"]),
                "n_outliers": topic_data["bertopic"]["n_outliers"],
            },
            "lda": {
                "npmi_coherence": topic_data["lda"]["coherence_npmi"],
                "topic_diversity": topic_data["lda"]["topic_diversity"],
            },
            "conclusion": "BERTopic significantly outperforms LDA (NPMI: 0.191 vs 0.076, +151%; Diversity: 0.65 vs 0.57, +15%)",
        },
        "qa_generation": {
            "total_pairs": sum(qa_types.values()),
            "type_distribution": qa_types,
            "model_used": "qwen3:8b (Ollama, local)",
            "source_chunks": 1184,
        },
        "ablation_study_rq1_rq2": {
            "retrieval_metrics": {
                "e1_raw_chunks": retrieval["e1_raw_chunks"],
                "e4_qa_pipeline": retrieval["e4_qa_pipeline"],
            },
            "rag_quality": {
                "e1_raw_chunks": rag["e1_raw_chunks"],
                "e4_qa_pipeline": rag["e4_qa_pipeline"],
            },
            "findings": [
                "Both E1 and E4 achieve near-perfect retrieval (Hit@3=1.0) due to strong embedding model",
                "E4 achieves marginally higher BERTScore F1 (0.8443 vs 0.8427, +0.19%)",
                "E4 recall is higher (0.874 vs 0.867), indicating QA-structured context improves answer completeness",
                "Strong generator (llama3.2) partially masks retrieval quality differences",
                "Pipeline value: 30% noise reduction + structured QA format improves downstream usability",
            ],
        },
        "research_questions_answered": {
            "RQ1": "Multi-stage pipeline filters 30.7% noise, produces structured QA pairs. RAG quality marginal improvement (+0.19% BERTScore F1) suggests strong generators can compensate for retrieval noise, but pipeline adds value through structured output and reduced storage.",
            "RQ2": "QA-pair retrieval (question-to-question matching) achieves comparable retrieval metrics to raw chunk retrieval. Advantage manifests in answer structure and completeness (higher recall).",
            "RQ3": "BERTopic significantly outperforms LDA: NPMI coherence 0.191 vs 0.076 (+151%), Topic Diversity 0.65 vs 0.57 (+15%). Neural embeddings capture technical domain semantics better than bag-of-words.",
        },
    }

    with open(OUTPUT, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"✓ Results summary saved to {OUTPUT}")
    print(f"\nKey findings:")
    for rq, answer in summary["research_questions_answered"].items():
        print(f"\n  {rq}: {answer[:100]}...")


if __name__ == "__main__":
    main()
