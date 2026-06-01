from gensim import corpora
from gensim.models import LdaModel
from gensim.utils import simple_preprocess

from src.infrastructure.config import PipelineConfig


class LdaRunner:
    """Runs Gensim LDA topic modeling."""

    def __init__(self, config: PipelineConfig):
        self.numberOfTopics = config.numberOfTopics

    def run(self, texts: list[str]) -> tuple[LdaModel, list, corpora.Dictionary, list[list[str]], dict[int, list[str]]]:
        print("\n--- LDA ---")
        print("  Preprocessing...")
        processedTexts = [simple_preprocess(text, deacc=True) for text in texts]

        dictionary = corpora.Dictionary(processedTexts)
        dictionary.filter_extremes(no_below=5, no_above=0.7)
        corpus = [dictionary.doc2bow(document) for document in processedTexts]

        print(f"  Dictionary size: {len(dictionary)}")
        print(f"  Fitting LDA with {self.numberOfTopics} topics...")

        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=self.numberOfTopics,
            random_state=42,
            passes=10,
            alpha="auto",
            per_word_topics=True,
        )

        topicWords: dict[int, list[str]] = {}
        for topicId in range(self.numberOfTopics):
            words = [word for word, _ in model.show_topic(topicId, topn=10)]
            topicWords[topicId] = words

        return model, corpus, dictionary, processedTexts, topicWords
