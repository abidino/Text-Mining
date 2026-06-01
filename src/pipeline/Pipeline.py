from pathlib import Path

from src.infrastructure.config import PipelineConfig
from src.infrastructure.repository import FileRepository
from src.service.parsing import DocumentParsingService
from src.service.enrichment import NerEnrichmentService, QualityScorer
from src.service.topic import TopicModelingService
from src.service.generation import QaGenerationService


class Pipeline:
    """Orchestrates the full text mining pipeline from raw documents to QA corpus."""

    def __init__(self, config: PipelineConfig = None):
        if config is None:
            self.config = PipelineConfig()
        else:
            self.config = config
        self.fileRepository = FileRepository()

    # ------------------------------------------------------------------
    # Stage 1: Parse raw documents -> raw_chunks.json
    # ------------------------------------------------------------------
    def runParsing(self) -> Path:
        print("\n" + "=" * 60)
        print("STAGE 1: Parsing Documents")
        print("=" * 60)

        parsingService = DocumentParsingService(self.config)
        chunks = parsingService.parseAllDocuments()

        outputPath = self.config.dataProcessedDirectory / "raw_chunks.json"
        self.fileRepository.writeJson([chunk.toDict() for chunk in chunks], outputPath)

        tokenCounts = [chunk.tokenCount for chunk in chunks]
        print(f"\nSaved {len(chunks)} chunks to {outputPath}")
        print(f"Tokens: min={min(tokenCounts)}, max={max(tokenCounts)}, avg={sum(tokenCounts) // len(tokenCounts)}")
        return outputPath

    # ------------------------------------------------------------------
    # Stage 2: NER enrichment -> chunks_with_entities.json
    # ------------------------------------------------------------------
    def runNerEnrichment(self) -> Path:
        print("\n" + "=" * 60)
        print("STAGE 2: NER Enrichment")
        print("=" * 60)

        inputPath = self.config.dataProcessedDirectory / "raw_chunks.json"
        chunks = self.fileRepository.readJson(inputPath)
        print(f"Loaded {len(chunks)} chunks")

        nerService = NerEnrichmentService(self.config)
        enrichedChunks = nerService.enrichChunks(chunks)

        outputPath = self.config.dataProcessedDirectory / "chunks_with_entities.json"
        self.fileRepository.writeJson(enrichedChunks, outputPath)
        print(f"Saved {len(enrichedChunks)} enriched chunks to {outputPath}")
        return outputPath

    # ------------------------------------------------------------------
    # Stage 3: Quality filtering -> filtered_chunks.json
    # ------------------------------------------------------------------
    def runQualityFilter(self) -> Path:
        print("\n" + "=" * 60)
        print("STAGE 3: Quality Filtering")
        print("=" * 60)

        inputPath = self.config.dataProcessedDirectory / "chunks_with_entities.json"
        chunks = self.fileRepository.readJson(inputPath)
        print(f"Loaded {len(chunks)} chunks")

        qualityScorer = QualityScorer(self.config)
        scoredChunks = qualityScorer.computeScores(chunks)
        filteredChunks, statistics = qualityScorer.filterChunks(scoredChunks)

        outputPath = self.config.dataProcessedDirectory / "filtered_chunks.json"
        statisticsPath = self.config.dataProcessedDirectory / "filtering_stats.json"
        self.fileRepository.writeJson(filteredChunks, outputPath)
        self.fileRepository.writeJson([statistics], statisticsPath)

        print(f"Retained {statistics['total_after']}/{statistics['total_before']} ({statistics['retention_rate']}%)")
        print(f"Saved to {outputPath}")
        return outputPath

    # ------------------------------------------------------------------
    # Stage 4: Topic modeling -> chunks_with_topics.json
    # ------------------------------------------------------------------
    def runTopicModeling(self) -> Path:
        print("\n" + "=" * 60)
        print("STAGE 4: Topic Modeling (BERTopic vs LDA)")
        print("=" * 60)

        inputPath = self.config.dataProcessedDirectory / "filtered_chunks.json"
        chunks = self.fileRepository.readJson(inputPath)
        texts = [chunk["text"] for chunk in chunks]
        print(f"Loaded {len(texts)} filtered chunks")

        topicModelingService = TopicModelingService(self.config)
        results, bertopicTopics, bertopicWords = topicModelingService.compareModels(texts)

        comparisonPath = self.config.dataProcessedDirectory / "topic_model_comparison.json"
        self.fileRepository.writeJson([results], comparisonPath)

        for index, chunk in enumerate(chunks):
            chunk["topic_id"] = int(bertopicTopics[index])
            chunk["topic_keywords"] = bertopicWords.get(bertopicTopics[index], [])[:5]

        outputPath = self.config.dataProcessedDirectory / "chunks_with_topics.json"
        self.fileRepository.writeJson(chunks, outputPath)
        print(f"Saved topics to {outputPath}")
        return outputPath

    # ------------------------------------------------------------------
    # Stage 5: QA generation -> qa_corpus.jsonl
    # ------------------------------------------------------------------
    def runQaGeneration(self) -> Path:
        print("\n" + "=" * 60)
        print("STAGE 5: QA Generation")
        print("=" * 60)

        inputPath = self.config.dataProcessedDirectory / "chunks_with_topics.json"
        outputPath = self.config.dataProcessedDirectory / "qa_corpus.jsonl"

        qaGenerationService = QaGenerationService(self.config)

        if not qaGenerationService.llmConnector.healthCheck():
            raise ConnectionError(
                f"LLM provider not reachable at {self.config.qaBaseUrl}. "
                f"Provider: {self.config.qaProvider}, Model: {self.config.qaModel}"
            )

        print(f"Provider: {self.config.qaProvider} | Model: {self.config.qaModel} | URL: {self.config.qaBaseUrl}")
        statistics = qaGenerationService.generateCorpus(inputPath, outputPath)

        print(f"\nQA type distribution:")
        for questionType, count in sorted(statistics["type_counts"].items()):
            print(f"  {questionType:15s}: {count:>4d}")

        return outputPath

    # ------------------------------------------------------------------
    # Run all stages sequentially
    # ------------------------------------------------------------------
    def runAll(self) -> None:
        self.runParsing()
        self.runNerEnrichment()
        self.runQualityFilter()
        self.runTopicModeling()
        self.runQaGeneration()
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
