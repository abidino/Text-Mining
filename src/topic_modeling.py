"""
Aşama 3: Semantik Kümeleme — BERTopic vs LDA Karşılaştırması
- BERTopic: all-MiniLM-L6-v2 → UMAP → HDBSCAN → c-TF-IDF
- LDA: Gensim ile bag-of-words tabanlı topic modeling
- Metrikler: Topic Coherence (NPMI), Topic Diversity
- RQ3'ü direkt yanıtlar
"""

import json
import numpy as np
from pathlib import Path
from collections import Counter

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel
from gensim.utils import simple_preprocess
from sklearn.feature_extraction.text import CountVectorizer


def load_chunks(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


# ============================================================
# BERTopic
# ============================================================

def run_bertopic(texts: list[str], n_topics: int = 15):
    """Run BERTopic clustering."""
    print("\n--- BERTopic ---")
    print("  Loading embedding model...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    print("  Computing embeddings...")
    embeddings = embedding_model.encode(texts, show_progress_bar=True, batch_size=64)
    
    print("  Fitting BERTopic...")
    topic_model = BERTopic(
        embedding_model=embedding_model,
        nr_topics=n_topics,
        min_topic_size=10,
        verbose=True
    )
    
    topics, probs = topic_model.fit_transform(texts, embeddings)
    
    # Get topic info
    topic_info = topic_model.get_topic_info()
    print(f"  Found {len(topic_info) - 1} topics (excluding outlier topic -1)")
    
    # Get top words per topic for coherence
    topic_words = {}
    for topic_id in topic_model.get_topics():
        if topic_id == -1:
            continue
        words = [word for word, _ in topic_model.get_topic(topic_id)[:10]]
        topic_words[topic_id] = words
    
    return topic_model, topics, topic_words, embeddings


# ============================================================
# LDA
# ============================================================

def run_lda(texts: list[str], n_topics: int = 15):
    """Run Gensim LDA."""
    print("\n--- LDA ---")
    
    # Preprocess
    print("  Preprocessing...")
    processed = [simple_preprocess(text, deacc=True) for text in texts]
    
    # Create dictionary and corpus
    dictionary = corpora.Dictionary(processed)
    dictionary.filter_extremes(no_below=5, no_above=0.7)
    corpus = [dictionary.doc2bow(doc) for doc in processed]
    
    print(f"  Dictionary size: {len(dictionary)}")
    print(f"  Fitting LDA with {n_topics} topics...")
    
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=n_topics,
        random_state=42,
        passes=10,
        alpha='auto',
        per_word_topics=True
    )
    
    # Get top words per topic
    topic_words = {}
    for topic_id in range(n_topics):
        words = [word for word, _ in lda_model.show_topic(topic_id, topn=10)]
        topic_words[topic_id] = words
    
    return lda_model, corpus, dictionary, processed, topic_words


# ============================================================
# Evaluation Metrics
# ============================================================

def compute_topic_coherence_npmi(topic_words: dict, texts: list[list[str]], dictionary):
    """Compute NPMI coherence using Gensim CoherenceModel."""
    topics_list = list(topic_words.values())
    
    cm = CoherenceModel(
        topics=topics_list,
        texts=texts,
        dictionary=dictionary,
        coherence='c_npmi'
    )
    
    per_topic = cm.get_coherence_per_topic()
    avg_coherence = cm.get_coherence()
    
    return avg_coherence, per_topic


def compute_topic_diversity(topic_words: dict, top_n: int = 10):
    """Topic Diversity = unique words / total words across all topics."""
    all_words = []
    for words in topic_words.values():
        all_words.extend(words[:top_n])
    
    unique_words = set(all_words)
    diversity = len(unique_words) / len(all_words) if all_words else 0
    
    return diversity


def main():
    project_root = Path(__file__).parent.parent
    input_path = project_root / "data" / "processed" / "filtered_chunks.json"
    output_path = project_root / "data" / "processed" / "topic_model_comparison.json"
    
    # Load filtered chunks
    chunks = load_chunks(input_path)
    texts = [c["text"] for c in chunks]
    print(f"Loaded {len(texts)} filtered chunks for topic modeling")
    
    n_topics = 15
    
    # --- Run BERTopic ---
    bertopic_model, bt_topics, bt_topic_words, embeddings = run_bertopic(texts, n_topics)
    
    # --- Run LDA ---
    lda_model, corpus, dictionary, processed_texts, lda_topic_words = run_lda(texts, n_topics)
    
    # --- Compute Metrics ---
    print("\n--- Computing Metrics ---")
    
    # Topic Diversity
    bt_diversity = compute_topic_diversity(bt_topic_words)
    lda_diversity = compute_topic_diversity(lda_topic_words)
    print(f"  BERTopic Topic Diversity: {bt_diversity:.4f}")
    print(f"  LDA Topic Diversity:      {lda_diversity:.4f}")
    
    # NPMI Coherence (use same preprocessed texts for fair comparison)
    # For BERTopic: need to convert topic words to format compatible with gensim
    bt_coherence, bt_per_topic = compute_topic_coherence_npmi(
        bt_topic_words, processed_texts, dictionary
    )
    lda_coherence, lda_per_topic = compute_topic_coherence_npmi(
        lda_topic_words, processed_texts, dictionary
    )
    
    print(f"  BERTopic NPMI Coherence: {bt_coherence:.4f}")
    print(f"  LDA NPMI Coherence:      {lda_coherence:.4f}")
    
    # --- Results Summary ---
    print(f"\n{'='*60}")
    print(f"Topic Modeling Comparison (RQ3)")
    print(f"{'='*60}")
    print(f"{'Metric':<25} {'BERTopic':>12} {'LDA':>12} {'Winner':>12}")
    print(f"{'-'*60}")
    
    bt_wins = 0
    
    print(f"{'Topic Coherence (NPMI)':<25} {bt_coherence:>12.4f} {lda_coherence:>12.4f} {'BERTopic' if bt_coherence > lda_coherence else 'LDA':>12}")
    if bt_coherence > lda_coherence:
        bt_wins += 1
        
    print(f"{'Topic Diversity':<25} {bt_diversity:>12.4f} {lda_diversity:>12.4f} {'BERTopic' if bt_diversity > lda_diversity else 'LDA':>12}")
    if bt_diversity > lda_diversity:
        bt_wins += 1
    
    print(f"\n  → {'BERTopic' if bt_wins >= 1 else 'LDA'} teknik corpus'ta daha iyi performans gösteriyor.")
    
    # --- Save Results ---
    results = {
        "n_topics": n_topics,
        "n_documents": len(texts),
        "bertopic": {
            "coherence_npmi": round(bt_coherence, 4),
            "topic_diversity": round(bt_diversity, 4),
            "per_topic_coherence": [round(x, 4) for x in bt_per_topic],
            "topic_words": {str(k): v for k, v in bt_topic_words.items()},
            "n_outliers": bt_topics.count(-1),
        },
        "lda": {
            "coherence_npmi": round(lda_coherence, 4),
            "topic_diversity": round(lda_diversity, 4),
            "per_topic_coherence": [round(x, 4) for x in lda_per_topic],
            "topic_words": lda_topic_words,
        },
        "conclusion": f"BERTopic {'>' if bt_coherence > lda_coherence else '<'} LDA on NPMI, "
                      f"BERTopic {'>' if bt_diversity > lda_diversity else '<'} LDA on Diversity"
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {output_path}")
    
    # Save BERTopic model for later use
    bertopic_path = project_root / "data" / "processed" / "bertopic_model"
    bertopic_model.save(str(bertopic_path))
    print(f"BERTopic model saved to {bertopic_path}")
    
    # Add topic labels to chunks and save
    enriched_path = project_root / "data" / "processed" / "chunks_with_topics.json"
    for i, chunk in enumerate(chunks):
        chunk["topic_id"] = int(bt_topics[i])
        if bt_topics[i] != -1 and bt_topics[i] in bt_topic_words:
            chunk["topic_keywords"] = bt_topic_words[bt_topics[i]][:5]
        else:
            chunk["topic_keywords"] = []
    
    with open(enriched_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Chunks with topics saved to {enriched_path}")


if __name__ == "__main__":
    main()
