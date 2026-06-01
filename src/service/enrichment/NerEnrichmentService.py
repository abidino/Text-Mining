from collections import Counter

import spacy

from src.infrastructure.config import PipelineConfig
from .EntityRulerFactory import EntityRulerFactory
from .RegexExtractor import RegexExtractor


class NerEnrichmentService:
    """Runs dual NER extraction (EntityRuler + regex) and computes entity density."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.nlpPipeline: spacy.Language = EntityRulerFactory.create()
        self.regexExtractor = RegexExtractor()

    def enrichChunks(self, chunks: list[dict]) -> list[dict]:
        enrichedChunks: list[dict] = []

        for index, chunk in enumerate(chunks):
            if chunk["token_count"] > self.config.maxTokenCount:
                continue

            entities = self.extractEntities(chunk["text"])
            tokenCount = max(chunk["token_count"], 1)
            entityDensity = len(entities) / (tokenCount / 100)
            typeCounts = Counter(entity["label"] for entity in entities)

            enrichedChunk = chunk.copy()
            enrichedChunk["entities"] = entities
            enrichedChunk["entity_count"] = len(entities)
            enrichedChunk["entity_density"] = round(entityDensity, 3)
            enrichedChunk["entity_types"] = dict(typeCounts)
            enrichedChunks.append(enrichedChunk)

            if (index + 1) % 500 == 0:
                print(f"  NER processed {index + 1}/{len(chunks)} chunks...")

        return enrichedChunks

    def extractEntities(self, text: str) -> list[dict]:
        # spaCy EntityRuler pass
        document = self.nlpPipeline(text)
        spacyEntities = [
            {"text": entity.text, "label": entity.label_, "start": entity.start_char, "end": entity.end_char}
            for entity in document.ents
        ]

        # Regex pass (complementary)
        regexEntities = self.regexExtractor.extract(text)

        # Merge with position-based deduplication
        seenSpans = {(entity["start"], entity["end"]) for entity in spacyEntities}
        mergedEntities = spacyEntities.copy()
        for entity in regexEntities:
            if (entity["start"], entity["end"]) not in seenSpans:
                mergedEntities.append(entity)

        return mergedEntities
