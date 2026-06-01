"""
LDA k Optimization — Grid Search for Optimal Topic Count

Runs LDA with k=5,8,10,12,15,18,20,25 and computes NPMI coherence for each.
Compares best LDA result against BERTopic (NPMI: 0.191).

Usage:
    uv run python scripts/LdaGridSearch.py
"""

import json
import sys
from pathlib import Path

from gensim import corpora
from gensim.models import CoherenceModel, LdaModel
from gensim.utils import simple_preprocess

projectRoot = Path(__file__).parent.parent
sys.path.insert(0, str(projectRoot))

K_VALUES = [5, 8, 10, 12, 15, 18, 20, 25]
RANDOM_SEED = 42
OUTPUT_PATH = projectRoot / "data" / "evaluation" / "lda_grid_search_results.json"


def runGridSearch():
    """Run LDA grid search over multiple k values."""
    filteredChunksPath = projectRoot / "data" / "processed" / "filtered_chunks.json"
    with open(filteredChunksPath, "r", encoding="utf-8") as file:
        filteredChunks = json.load(file)

    texts = [chunk["text"] for chunk in filteredChunks]
    print(f"Loaded {len(texts)} filtered chunks for LDA grid search.\n")

    # Preprocessing (same as LdaRunner)
    processedTexts = [simple_preprocess(text, deacc=True) for text in texts]
    dictionary = corpora.Dictionary(processedTexts)
    dictionary.filter_extremes(no_below=5, no_above=0.7)
    corpus = [dictionary.doc2bow(document) for document in processedTexts]

    print(f"Dictionary size: {len(dictionary)}")
    print(f"Corpus size: {len(corpus)}")
    print(f"\n{'='*70}")
    print(f"LDA GRID SEARCH — k values: {K_VALUES}")
    print(f"{'='*70}\n")

    results = []
    bestCoherence = -999
    bestK = None

    for k in K_VALUES:
        print(f"  Training LDA with k={k}...", end="", flush=True)

        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=RANDOM_SEED,
            passes=10,
            alpha="auto",
            per_word_topics=True,
        )

        topicWords = {}
        for topicId in range(k):
            words = [word for word, _ in model.show_topic(topicId, topn=10)]
            topicWords[topicId] = words

        coherenceModel = CoherenceModel(
            topics=list(topicWords.values()),
            texts=processedTexts,
            dictionary=dictionary,
            coherence="c_npmi",
        )
        coherenceScore = coherenceModel.get_coherence()

        # Topic Diversity
        allWords = [word for words in topicWords.values() for word in words[:10]]
        diversity = len(set(allWords)) / len(allWords) if allWords else 0

        print(f" NPMI={coherenceScore:.4f}, Diversity={diversity:.4f}")

        results.append({
            "k": k,
            "coherence_npmi": round(coherenceScore, 4),
            "topic_diversity": round(diversity, 4),
            "topic_words": {str(key): value for key, value in topicWords.items()},
        })

        if coherenceScore > bestCoherence:
            bestCoherence = coherenceScore
            bestK = k

    print(f"\n{'='*70}")
    print(f"GRID SEARCH RESULTS")
    print(f"{'='*70}")
    print(f"  Best LDA: k={bestK}, NPMI={bestCoherence:.4f}")
    print(f"  BERTopic (reference): NPMI=0.1910")
    print(f"  BERTopic advantage: {((0.1910 - bestCoherence) / abs(bestCoherence)) * 100:.1f}% higher NPMI")
    print(f"{'='*70}\n")

    summary = {
        "grid_search_results": results,
        "best_lda_k": bestK,
        "best_lda_npmi": bestCoherence,
        "bertopic_npmi": 0.1910,
        "bertopic_advantage_percent": round(((0.1910 - bestCoherence) / abs(bestCoherence)) * 100, 1),
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    runGridSearch()
