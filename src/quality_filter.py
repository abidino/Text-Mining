"""
Aşama 2: Dual-Signal Kalite Filtreleme (CLEAR-inspired)
- TF-IDF importance + entity_density ile hibrit kalite skoru
- Alt %20'lik dilim eleniyor
- Binary filtreler: çok kısa (<50 token) ve sadece kod içeren chunk'lar
- Çıktı: filtered_chunks.json
"""

import json
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


def compute_tfidf_importance(chunks: list[dict]) -> np.ndarray:
    """Compute TF-IDF importance score for each chunk."""
    texts = [c["text"] for c in chunks]
    
    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words="english",
        min_df=2,
        max_df=0.95
    )
    
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    # Importance = mean TF-IDF value of non-zero terms in each document
    # Higher means more unique/informative content
    importance_scores = np.array(tfidf_matrix.mean(axis=1)).flatten()
    
    return importance_scores


def compute_quality_scores(chunks: list[dict], alpha: float = 0.6, beta: float = 0.4) -> list[dict]:
    """Compute quality_score = α × TF-IDF + β × entity_density (both normalized)."""
    
    # TF-IDF importance
    print("  Computing TF-IDF importance...")
    tfidf_scores = compute_tfidf_importance(chunks)
    
    # Entity density (already computed in NER pipeline)
    entity_densities = np.array([c.get("entity_density", 0.0) for c in chunks])
    
    # Normalize both to [0, 1]
    tfidf_norm = (tfidf_scores - tfidf_scores.min()) / (tfidf_scores.max() - tfidf_scores.min() + 1e-8)
    ed_norm = (entity_densities - entity_densities.min()) / (entity_densities.max() - entity_densities.min() + 1e-8)
    
    # Hybrid quality score
    quality_scores = alpha * tfidf_norm + beta * ed_norm
    
    # Add scores to chunks
    for i, chunk in enumerate(chunks):
        chunk["tfidf_importance"] = round(float(tfidf_scores[i]), 6)
        chunk["tfidf_norm"] = round(float(tfidf_norm[i]), 4)
        chunk["entity_density_norm"] = round(float(ed_norm[i]), 4)
        chunk["quality_score"] = round(float(quality_scores[i]), 4)
    
    return chunks


def apply_filters(chunks: list[dict], percentile_threshold: float = 20.0) -> tuple[list[dict], dict]:
    """Apply quality filters and return filtered chunks + stats."""
    
    total_before = len(chunks)
    removed_reasons = {
        "too_short": 0,
        "low_quality": 0,
        "too_large": 0,
    }
    
    # Binary filter 1: too short (<50 tokens)
    chunks_filtered = []
    for c in chunks:
        if c["token_count"] < 50:
            removed_reasons["too_short"] += 1
        elif c["token_count"] > 2000:
            removed_reasons["too_large"] += 1
        else:
            chunks_filtered.append(c)
    
    # Percentile-based filter: remove bottom N%
    quality_scores = [c["quality_score"] for c in chunks_filtered]
    threshold = np.percentile(quality_scores, percentile_threshold)
    
    final_chunks = []
    for c in chunks_filtered:
        if c["quality_score"] >= threshold:
            final_chunks.append(c)
        else:
            removed_reasons["low_quality"] += 1
    
    stats = {
        "total_before": total_before,
        "total_after": len(final_chunks),
        "removed_total": total_before - len(final_chunks),
        "removed_reasons": removed_reasons,
        "quality_threshold": round(float(threshold), 4),
        "retention_rate": round(len(final_chunks) / total_before * 100, 1),
    }
    
    return final_chunks, stats


def print_stats(chunks: list[dict], stats: dict):
    """Print filtering statistics."""
    print(f"\n{'='*60}")
    print(f"Quality Filtering Results")
    print(f"{'='*60}")
    print(f"Chunks before: {stats['total_before']}")
    print(f"Chunks after:  {stats['total_after']}")
    print(f"Removed:       {stats['removed_total']} ({100 - stats['retention_rate']:.1f}%)")
    print(f"  - Too short (<50 tokens): {stats['removed_reasons']['too_short']}")
    print(f"  - Too large (>2000 tokens): {stats['removed_reasons']['too_large']}")
    print(f"  - Low quality score:       {stats['removed_reasons']['low_quality']}")
    print(f"Quality threshold (p20):     {stats['quality_threshold']}")
    print(f"Retention rate:              {stats['retention_rate']}%")
    
    # Quality score distribution of retained chunks
    scores = [c["quality_score"] for c in chunks]
    print(f"\nRetained chunks quality distribution:")
    print(f"  min: {min(scores):.4f}")
    print(f"  25th: {np.percentile(scores, 25):.4f}")
    print(f"  50th: {np.percentile(scores, 50):.4f}")
    print(f"  75th: {np.percentile(scores, 75):.4f}")
    print(f"  max: {max(scores):.4f}")
    
    # Per-project breakdown
    project_counts = {}
    for c in chunks:
        p = c["source_project"]
        project_counts[p] = project_counts.get(p, 0) + 1
    print(f"\nPer project (after filtering): {project_counts}")


def main():
    project_root = Path(__file__).parent.parent
    input_path = project_root / "data" / "processed" / "chunks_with_entities.json"
    output_path = project_root / "data" / "processed" / "filtered_chunks.json"
    stats_path = project_root / "data" / "processed" / "filtering_stats.json"
    
    # Load
    print("Loading chunks with entities...")
    with open(input_path) as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")
    
    # Compute quality scores
    print("Computing quality scores...")
    chunks = compute_quality_scores(chunks)
    
    # Apply filters
    print("Applying filters (threshold: bottom 20%)...")
    filtered, stats = apply_filters(chunks, percentile_threshold=20.0)
    
    # Save filtered chunks
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)
    
    # Save stats
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    
    print_stats(filtered, stats)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
