"""
Day 5 — Visualization: Generate all charts for the final report.

Produces:
  1. Pipeline overview statistics bar chart
  2. Topic model comparison (BERTopic vs LDA)
  3. QA type distribution pie chart
  4. Ablation study comparison (retrieval + RAG metrics)
  5. Per-topic coherence comparison

Output: data/figures/
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import seaborn as sns

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

FIGURES_DIR = Path("data/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path("data/processed")
EVAL_DIR = Path("data/evaluation")


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ============================================================
# 1. Pipeline Statistics — funnel chart
# ============================================================
def plot_pipeline_funnel():
    raw_count = 1709
    ner_count = 1708
    filtered_count = 1184
    qa_count = 1182

    stages = ["Raw Chunks\n(Parsing)", "NER Enriched", "Quality\nFiltered", "QA Pairs\n(Generated)"]
    counts = [raw_count, ner_count, filtered_count, qa_count]
    colors = sns.color_palette("Blues_d", 4)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(stages, counts, color=colors, edgecolor="white", linewidth=1.5)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
                f"{count}", va="center", fontweight="bold", fontsize=12)

    ax.set_xlabel("Number of Documents")
    ax.set_title("Multi-Stage Pipeline: Document Count per Stage", fontweight="bold", pad=15)
    ax.set_xlim(0, max(counts) * 1.15)
    ax.invert_yaxis()

    # Add retention percentages
    ax.text(filtered_count / 2, 2, f"Retention: {filtered_count/raw_count*100:.1f}%",
            ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")

    plt.savefig(FIGURES_DIR / "01_pipeline_funnel.png")
    plt.close()
    print("  ✓ 01_pipeline_funnel.png")


# ============================================================
# 2. Topic Model Comparison — BERTopic vs LDA
# ============================================================
def plot_topic_comparison():
    data = load_json(DATA_DIR / "topic_model_comparison.json")

    metrics = ["NPMI Coherence", "Topic Diversity"]
    bertopic_vals = [data["bertopic"]["coherence_npmi"], data["bertopic"]["topic_diversity"]]
    lda_vals = [data["lda"]["coherence_npmi"], data["lda"]["topic_diversity"]]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, bertopic_vals, width, label="BERTopic", color="#2196F3", edgecolor="white")
    bars2 = ax.bar(x + width / 2, lda_vals, width, label="LDA", color="#FF9800", edgecolor="white")

    ax.set_ylabel("Score")
    ax.set_title("Topic Model Comparison: BERTopic vs LDA (RQ3)", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 0.8)

    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(f"{height:.3f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=11, fontweight="bold")

    plt.savefig(FIGURES_DIR / "02_topic_comparison.png")
    plt.close()
    print("  ✓ 02_topic_comparison.png")


# ============================================================
# 3. QA Type Distribution
# ============================================================
def plot_qa_distribution():
    types = {}
    with open(DATA_DIR / "qa_corpus.jsonl") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                types[d["type"]] = types.get(d["type"], 0) + 1

    labels = list(types.keys())
    values = list(types.values())
    colors = ["#4CAF50", "#2196F3", "#FF5722", "#9C27B0"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    wedges, texts, autotexts = ax1.pie(values, labels=labels, autopct="%1.1f%%",
                                        colors=colors, startangle=90,
                                        textprops={"fontsize": 11})
    ax1.set_title("QA Type Distribution", fontweight="bold")

    # Bar chart
    ax2.bar(labels, values, color=colors, edgecolor="white", linewidth=1.5)
    ax2.set_ylabel("Count")
    ax2.set_title(f"QA Corpus: {sum(values)} Total Pairs", fontweight="bold")
    for i, v in enumerate(values):
        ax2.text(i, v + 5, str(v), ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_qa_distribution.png")
    plt.close()
    print("  ✓ 03_qa_distribution.png")


# ============================================================
# 4. Ablation Study — E1 vs E4
# ============================================================
def plot_ablation():
    retrieval = load_json(EVAL_DIR / "retrieval_metrics.json")
    rag = load_json(EVAL_DIR / "rag_evaluation_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # --- Retrieval metrics ---
    metrics_r = ["Hit@1", "Hit@3", "MRR"]
    e1_r = [retrieval["e1_raw_chunks"]["hit@1"], retrieval["e1_raw_chunks"]["hit@3"], retrieval["e1_raw_chunks"]["mrr"]]
    e4_r = [retrieval["e4_qa_pipeline"]["hit@1"], retrieval["e4_qa_pipeline"]["hit@3"], retrieval["e4_qa_pipeline"]["mrr"]]

    x = np.arange(len(metrics_r))
    width = 0.35
    bars1 = ax1.bar(x - width / 2, e1_r, width, label="E1 (Raw Chunks)", color="#EF5350")
    bars2 = ax1.bar(x + width / 2, e4_r, width, label="E4 (QA Pipeline)", color="#66BB6A")

    ax1.set_ylabel("Score")
    ax1.set_title("Retrieval Metrics", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_r)
    ax1.set_ylim(0.9, 1.02)
    ax1.legend(loc="lower right")

    for bar in bars1 + bars2:
        height = bar.get_height()
        ax1.annotate(f"{height:.3f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10)

    # --- RAG metrics ---
    metrics_g = ["BERTScore\nPrecision", "BERTScore\nRecall", "BERTScore\nF1"]
    e1_g = [rag["e1_raw_chunks"]["bert_score"]["precision"],
            rag["e1_raw_chunks"]["bert_score"]["recall"],
            rag["e1_raw_chunks"]["bert_score"]["f1"]]
    e4_g = [rag["e4_qa_pipeline"]["bert_score"]["precision"],
            rag["e4_qa_pipeline"]["bert_score"]["recall"],
            rag["e4_qa_pipeline"]["bert_score"]["f1"]]

    x2 = np.arange(len(metrics_g))
    bars3 = ax2.bar(x2 - width / 2, e1_g, width, label="E1 (Raw Chunks)", color="#EF5350")
    bars4 = ax2.bar(x2 + width / 2, e4_g, width, label="E4 (QA Pipeline)", color="#66BB6A")

    ax2.set_ylabel("Score")
    ax2.set_title("RAG Generation Quality (BERTScore)", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_g)
    ax2.set_ylim(0.75, 0.92)
    ax2.legend(loc="lower right")

    for bar in bars3 + bars4:
        height = bar.get_height()
        ax2.annotate(f"{height:.4f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.suptitle("Ablation Study: E1 (Baseline) vs E4 (Full Pipeline)", fontweight="bold", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_ablation_comparison.png")
    plt.close()
    print("  ✓ 04_ablation_comparison.png")


# ============================================================
# 5. Per-Topic Coherence Comparison
# ============================================================
def plot_per_topic_coherence():
    data = load_json(DATA_DIR / "topic_model_comparison.json")

    bt_coherence = data["bertopic"]["per_topic_coherence"]
    lda_coherence = data["lda"]["per_topic_coherence"]

    fig, ax = plt.subplots(figsize=(12, 5))

    x_bt = range(len(bt_coherence))
    x_lda = range(len(lda_coherence))

    ax.bar([i - 0.2 for i in x_bt], bt_coherence, width=0.4, label="BERTopic", color="#2196F3", alpha=0.8)
    ax.bar([i + 0.2 for i in x_lda], lda_coherence, width=0.4, label="LDA", color="#FF9800", alpha=0.8)

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(y=np.mean(bt_coherence), color="#1565C0", linestyle="--", linewidth=1, alpha=0.7, label=f"BERTopic avg ({np.mean(bt_coherence):.3f})")
    ax.axhline(y=np.mean(lda_coherence), color="#E65100", linestyle="--", linewidth=1, alpha=0.7, label=f"LDA avg ({np.mean(lda_coherence):.3f})")

    ax.set_xlabel("Topic ID")
    ax.set_ylabel("NPMI Coherence")
    ax.set_title("Per-Topic NPMI Coherence: BERTopic vs LDA", fontweight="bold", pad=15)
    ax.legend(loc="upper right")
    ax.set_xticks(range(max(len(bt_coherence), len(lda_coherence))))

    plt.savefig(FIGURES_DIR / "05_per_topic_coherence.png")
    plt.close()
    print("  ✓ 05_per_topic_coherence.png")


# ============================================================
# 6. Entity Type Distribution (from NER)
# ============================================================
def plot_entity_distribution():
    with open(DATA_DIR / "chunks_with_entities.json") as f:
        chunks = json.load(f)

    entity_types = {}
    for chunk in chunks:
        for ent in chunk.get("entities", []):
            etype = ent.get("type", ent.get("label", "UNKNOWN"))
            entity_types[etype] = entity_types.get(etype, 0) + 1

    if not entity_types:
        print("  ⚠ No entity data found, skipping")
        return

    sorted_types = sorted(entity_types.items(), key=lambda x: x[1], reverse=True)
    labels = [t[0] for t in sorted_types[:10]]
    values = [t[1] for t in sorted_types[:10]]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("viridis", len(labels))
    bars = ax.barh(labels, values, color=colors, edgecolor="white")
    ax.set_xlabel("Count")
    ax.set_title(f"Named Entity Distribution (Top 10, Total: {sum(entity_types.values())})", fontweight="bold", pad=15)
    ax.invert_yaxis()

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=10)

    plt.savefig(FIGURES_DIR / "06_entity_distribution.png")
    plt.close()
    print("  ✓ 06_entity_distribution.png")


# ============================================================
# Main
# ============================================================
def main():
    print("\n" + "=" * 50)
    print("  DAY 5 — GENERATING VISUALIZATIONS")
    print("=" * 50 + "\n")

    plot_pipeline_funnel()
    plot_topic_comparison()
    plot_qa_distribution()
    plot_ablation()
    plot_per_topic_coherence()
    plot_entity_distribution()

    print(f"\n✓ All figures saved to {FIGURES_DIR}/")
    print(f"  Total: {len(list(FIGURES_DIR.glob('*.png')))} charts")


if __name__ == "__main__":
    main()
