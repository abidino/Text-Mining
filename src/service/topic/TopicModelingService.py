from gensim import corpora
from gensim.models import CoherenceModel

from src.infrastructure.config import PipelineConfig
from .BertopicRunner import BertopicRunner
from .LdaRunner import LdaRunner


class TopicModelingService:
    """Orchestrates BERTopic vs LDA comparison and computes metrics (RQ3)."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.bertopicRunner = BertopicRunner(config)
        self.ldaRunner = LdaRunner(config)

    def compareModels(self, texts: list[str]) -> tuple[dict, list[int], dict[int, list[str]]]:
        """Run both models, compute metrics, return (results, bertopic_topics, bertopic_words)."""
        # BERTopic
        bertopicModel, bertopicTopics, bertopicWords = self.bertopicRunner.run(texts)

        # LDA
        _, corpus, dictionary, processedTexts, ldaWords = self.ldaRunner.run(texts)

        # Metrics
        print("\n--- Computing Metrics ---")
        bertopicCoherence, bertopicPerTopic = self.computeCoherenceNpmi(bertopicWords, processedTexts, dictionary)
        ldaCoherence, ldaPerTopic = self.computeCoherenceNpmi(ldaWords, processedTexts, dictionary)
        bertopicDiversity = self.computeTopicDiversity(bertopicWords)
        ldaDiversity = self.computeTopicDiversity(ldaWords)

        print(f"  BERTopic NPMI: {bertopicCoherence:.4f} | Diversity: {bertopicDiversity:.4f}")
        print(f"  LDA      NPMI: {ldaCoherence:.4f} | Diversity: {ldaDiversity:.4f}")

        results = {
            "n_topics": self.config.numberOfTopics,
            "n_documents": len(texts),
            "bertopic": {
                "coherence_npmi": round(bertopicCoherence, 4),
                "topic_diversity": round(bertopicDiversity, 4),
                "per_topic_coherence": [round(value, 4) for value in bertopicPerTopic],
                "topic_words": {str(key): value for key, value in bertopicWords.items()},
                "n_outliers": bertopicTopics.count(-1),
            },
            "lda": {
                "coherence_npmi": round(ldaCoherence, 4),
                "topic_diversity": round(ldaDiversity, 4),
                "per_topic_coherence": [round(value, 4) for value in ldaPerTopic],
                "topic_words": ldaWords,
            },
            "conclusion": (
                f"BERTopic {'>' if bertopicCoherence > ldaCoherence else '<'} LDA on NPMI, "
                f"BERTopic {'>' if bertopicDiversity > ldaDiversity else '<'} LDA on Diversity"
            ),
        }

        return results, bertopicTopics, bertopicWords

    @staticmethod
    def computeCoherenceNpmi(topicWords: dict, texts: list[list[str]], dictionary: corpora.Dictionary):
        coherenceModel = CoherenceModel(
            topics=list(topicWords.values()),
            texts=texts,
            dictionary=dictionary,
            coherence="c_npmi",
        )
        return coherenceModel.get_coherence(), coherenceModel.get_coherence_per_topic()

    @staticmethod
    def computeTopicDiversity(topicWords: dict, topN: int = 10) -> float:
        allWords = [word for words in topicWords.values() for word in words[:topN]]
        if allWords:
            return len(set(allWords)) / len(allWords)
        else:
            return 0
