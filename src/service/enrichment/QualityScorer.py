import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.infrastructure.config import PipelineConfig


class QualityScorer:
    """Computes hybrid quality score (TF-IDF + entity density) and filters chunks."""

    def __init__(self, config: PipelineConfig):
        self.alpha = config.qualityAlpha
        self.beta = config.qualityBeta
        self.percentileThreshold = config.qualityPercentileThreshold
        self.minTokenCount = config.minTokenCount
        self.maxTokenCount = config.maxTokenCount

    def computeScores(self, chunks: list[dict]) -> list[dict]:
        """Add normalized quality_score to each chunk."""
        tfidfScores = self.computeTfidf(chunks)
        entityDensities = np.array([chunk.get("entity_density", 0.0) for chunk in chunks])

        normalizedTfidf = self.normalize(tfidfScores)
        normalizedEntityDensity = self.normalize(entityDensities)
        qualityScores = self.alpha * normalizedTfidf + self.beta * normalizedEntityDensity

        for index, chunk in enumerate(chunks):
            chunk["tfidf_importance"] = round(float(tfidfScores[index]), 6)
            chunk["tfidf_norm"] = round(float(normalizedTfidf[index]), 4)
            chunk["entity_density_norm"] = round(float(normalizedEntityDensity[index]), 4)
            chunk["quality_score"] = round(float(qualityScores[index]), 4)

        return chunks

    def filterChunks(self, chunks: list[dict]) -> tuple[list[dict], dict]:
        """Apply binary + percentile filters. Returns (filtered_chunks, statistics)."""
        totalBefore = len(chunks)
        removedReasons = {"too_short": 0, "too_large": 0, "low_quality": 0}

        # Binary filters
        afterBinaryFilter = []
        for chunk in chunks:
            if chunk["token_count"] < self.minTokenCount:
                removedReasons["too_short"] = removedReasons["too_short"] + 1
            elif chunk["token_count"] > self.maxTokenCount:
                removedReasons["too_large"] = removedReasons["too_large"] + 1
            else:
                afterBinaryFilter.append(chunk)

        # Percentile filter
        scores = [chunk["quality_score"] for chunk in afterBinaryFilter]
        threshold = float(np.percentile(scores, self.percentileThreshold))

        finalChunks = []
        for chunk in afterBinaryFilter:
            if chunk["quality_score"] >= threshold:
                finalChunks.append(chunk)
            else:
                removedReasons["low_quality"] = removedReasons["low_quality"] + 1

        statistics = {
            "total_before": totalBefore,
            "total_after": len(finalChunks),
            "removed_total": totalBefore - len(finalChunks),
            "removed_reasons": removedReasons,
            "quality_threshold": round(threshold, 4),
            "retention_rate": round(len(finalChunks) / totalBefore * 100, 1),
        }
        return finalChunks, statistics

    @staticmethod
    def computeTfidf(chunks: list[dict]) -> np.ndarray:
        texts = [chunk["text"] for chunk in chunks]
        vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", min_df=2, max_df=0.95)
        matrix = vectorizer.fit_transform(texts)
        return np.array(matrix.mean(axis=1)).flatten()

    @staticmethod
    def normalize(array: np.ndarray) -> np.ndarray:
        return (array - array.min()) / (array.max() - array.min() + 1e-8)
