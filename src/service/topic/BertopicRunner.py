from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

from src.infrastructure.config import PipelineConfig


class BertopicRunner:
    """Runs BERTopic clustering on chunk texts."""

    def __init__(self, config: PipelineConfig):
        self.numberOfTopics = config.numberOfTopics
        self.minTopicSize = config.minTopicSize

    def run(self, texts: list[str]) -> tuple[BERTopic, list[int], dict[int, list[str]]]:
        print("\n--- BERTopic ---")
        print("  Loading embedding model...")
        embeddingModel = SentenceTransformer("all-MiniLM-L6-v2")

        print("  Computing embeddings...")
        embeddings = embeddingModel.encode(texts, show_progress_bar=True, batch_size=64)

        print("  Fitting BERTopic...")
        model = BERTopic(
            embedding_model=embeddingModel,
            nr_topics=self.numberOfTopics,
            min_topic_size=self.minTopicSize,
            verbose=True,
        )
        topics, _ = model.fit_transform(texts, embeddings)

        topicWords: dict[int, list[str]] = {}
        for topicId in model.get_topics():
            if topicId == -1:
                continue
            words = [word for word, _ in model.get_topic(topicId)[:10]]
            topicWords[topicId] = words

        topicCount = len(model.get_topic_info()) - 1
        print(f"  Found {topicCount} topics (excluding outlier -1)")

        return model, topics, topicWords
