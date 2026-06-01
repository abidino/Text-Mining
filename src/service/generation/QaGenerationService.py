import gc
import json
import random
import time
from pathlib import Path
from typing import Optional

from src.domain.enum import QuestionType
from src.infrastructure.config import PipelineConfig
from src.infrastructure.connector import LlmConnector
from src.infrastructure.repository import FileRepository
from .PromptTemplates import PROMPT_TEMPLATES
from .ResponseParser import ResponseParser


class QaGenerationService:
    """Generates QA pairs from enriched chunks using LLM, streaming results to disk."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.llmConnector = LlmConnector(
            baseUrl=config.qaBaseUrl,
            modelName=config.qaModel,
            provider=config.qaProvider,
            timeout=config.qaTimeout,
            maxRetries=config.qaMaxRetries,
        )
        self.responseParser = ResponseParser()

    def generateCorpus(self, inputPath: Path, outputPath: Path) -> dict:
        """Stream chunks, generate QA pairs, write immediately to JSONL with resume support."""
        totalChunks = FileRepository.countJsonArray(inputPath)
        completedChunkIds = self.loadCompletedChunkIds(outputPath)
        alreadyDoneCount = len(completedChunkIds)

        if alreadyDoneCount > 0:
            print(f"\n[RESUME] Skipping {alreadyDoneCount} already-processed chunks.")

        remainingCount = totalChunks - alreadyDoneCount
        print(f"\nGenerating QA: {remainingCount} remaining / {totalChunks} total")

        successCount = alreadyDoneCount
        failedCount = 0
        typeCounts: dict[str, int] = {}
        processedInSession = 0

        with open(outputPath, "a", encoding="utf-8") as outputFile:
            for chunk in FileRepository.streamJsonArray(inputPath):
                if chunk["id"] in completedChunkIds:
                    continue

                processedInSession = processedInSession + 1
                qaPair = self.generateSingleQaPair(chunk)

                if qaPair:
                    outputFile.write(json.dumps(qaPair, ensure_ascii=False) + "\n")
                    outputFile.flush()
                    successCount = successCount + 1
                    questionType = qaPair.get("type", "unknown")
                    typeCounts[questionType] = typeCounts.get(questionType, 0) + 1
                    status = "✓"
                else:
                    failedCount = failedCount + 1
                    status = "✗"

                if processedInSession % 10 == 0:
                    rate = successCount / (alreadyDoneCount + processedInSession) * 100
                    print(f"  [{alreadyDoneCount + processedInSession:>4d}/{totalChunks}] {status} | Success: {rate:.1f}% | Written: {successCount}")

                time.sleep(self.config.qaDelayBetweenCalls)

        gc.collect()
        print(f"\nDone: {successCount - alreadyDoneCount} new, {failedCount} failed. Total: {successCount}")
        return {"total": totalChunks, "success": successCount, "failed": failedCount, "type_counts": typeCounts}

    def generateSingleQaPair(self, chunk: dict) -> Optional[dict]:
        questionType = random.choice(list(QuestionType))
        prompt = PROMPT_TEMPLATES[questionType].format(context=chunk["text"])

        responseText = self.llmConnector.generate(prompt, temperature=self.config.qaTemperature)
        if not responseText:
            return None

        qaPair = self.responseParser.parse(responseText)
        if not qaPair:
            return None
        if not self.responseParser.validate(qaPair):
            return None

        qaPair["chunk_id"] = chunk["id"]
        qaPair["source_file"] = chunk["source_file"]
        qaPair["source_project"] = chunk["source_project"]
        qaPair["topic_id"] = chunk.get("topic_id", -1)
        qaPair["topic_keywords"] = chunk.get("topic_keywords", [])
        return qaPair

    @staticmethod
    def loadCompletedChunkIds(outputPath: Path) -> set[str]:
        completedIds: set[str] = set()
        if not outputPath.exists():
            return completedIds
        with open(outputPath, encoding="utf-8") as file:
            for line in file:
                strippedLine = line.strip()
                if not strippedLine:
                    continue
                try:
                    jsonObject = json.loads(strippedLine)
                    if "chunk_id" in jsonObject:
                        completedIds.add(jsonObject["chunk_id"])
                except json.JSONDecodeError:
                    continue
        return completedIds
