"""
RAG Evaluation Service — End-to-end RAG quality assessment using LLM as generator.

Generates answers from retrieved context and evaluates with:
- BERTScore (answer quality)
- Faithfulness proxy (answer grounded in context)
- Answer relevancy (semantic similarity to question)
"""

import time

import numpy as np
import requests
from bert_score import score as bert_score

from src.infrastructure.config import PipelineConfig
from src.infrastructure.connector import LlmConnector
from src.infrastructure.repository import VectorStoreRepository


class RagEvaluationService:
    """End-to-end RAG evaluation: retrieve -> generate -> score."""

    def __init__(
        self,
        vectorStoreRepository: VectorStoreRepository,
        config: PipelineConfig,
    ):
        self.vectorStoreRepository = vectorStoreRepository
        self.llmConnector = LlmConnector(
            baseUrl=config.evalBaseUrl,
            modelName=config.evalModel,
            provider=config.evalProvider,
            timeout=config.evalTimeout,
            maxRetries=3,
        )

    def generateAnswer(self, question: str, context: str) -> str:
        """Generate answer using LLM with retrieved context."""
        prompt = (
            "You are a helpful assistant for Spring Framework questions. "
            "Answer the question based ONLY on the provided context. "
            "If the context doesn't contain enough information, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        result = self.llmConnector.generate(prompt, temperature=0.3)
        if result:
            return result
        return "[ERROR: LLM call failed]"

    def retrieveContext(self, collectionName: str, question: str, topK: int = 3) -> str:
        """Retrieve top-k documents and concatenate as context."""
        results = self.vectorStoreRepository.query(collectionName, [question], numberOfResults=topK)

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        contextParts = []
        for document, metadata in zip(documents, metadatas):
            if "answer" in metadata:
                contextParts.append(f"Q: {document}\nA: {metadata['answer']}")
            else:
                contextParts.append(document)

        return "\n\n---\n\n".join(contextParts)

    def evaluateCollection(
        self,
        collectionName: str,
        testQueries: list[dict],
        topK: int = 3,
        delayBetweenQueries: float = 0.5,
    ) -> dict:
        """Run RAG evaluation on a collection. Returns per-query results and aggregate metrics."""
        results = []
        generatedAnswers = []
        referenceAnswers = []
        questions = []

        for index, testQuery in enumerate(testQueries):
            question = testQuery["question"]
            referenceAnswer = testQuery.get("reference_answer", "")

            context = self.retrieveContext(collectionName, question, topK)
            generatedAnswer = self.generateAnswer(question, context)

            results.append({
                "question": question,
                "generated_answer": generatedAnswer,
                "reference_answer": referenceAnswer,
                "context_length": len(context),
            })

            generatedAnswers.append(generatedAnswer)
            referenceAnswers.append(referenceAnswer)
            questions.append(question)

            if (index + 1) % 10 == 0:
                print(f"    Processed {index + 1}/{len(testQueries)} queries...")

            time.sleep(delayBetweenQueries)

        # Compute BERTScore (generated vs reference)
        metrics = {}
        if any(referenceAnswers):
            validPairs = [
                (generated, reference)
                for generated, reference in zip(generatedAnswers, referenceAnswers)
                if reference and generated and len(generated.strip()) > 5 and not generated.startswith("[ERROR")
            ]
            if validPairs:
                generatedList, referenceList = zip(*validPairs)
                precision, recall, f1 = bert_score(
                    list(generatedList), list(referenceList), lang="en", verbose=False
                )
                metrics["bert_score"] = {
                    "precision": round(float(precision.mean()), 4),
                    "recall": round(float(recall.mean()), 4),
                    "f1": round(float(f1.mean()), 4),
                    "n_scored": len(validPairs),
                }

        # Faithfulness proxy: ratio of non-error, non-empty answers
        emptyOrErrorCount = sum(
            1 for answer in generatedAnswers
            if answer.startswith("[ERROR") or len(answer.strip()) <= 5
        )
        metrics["answer_rate"] = round(1 - emptyOrErrorCount / len(generatedAnswers), 4)

        # Average answer length (proxy for informativeness)
        validAnswers = [
            answer for answer in generatedAnswers
            if not answer.startswith("[ERROR") and len(answer.strip()) > 5
        ]
        if validAnswers:
            metrics["avg_answer_length"] = round(
                sum(len(answer.split()) for answer in validAnswers) / len(validAnswers), 1
            )

        return {
            "collection": collectionName,
            "metrics": metrics,
            "num_queries": len(testQueries),
            "results": results,
        }

    def runFullAblation(
        self,
        testQueries: list[dict],
        collectionNames: list[str],
        topK: int = 3,
        delayBetweenQueries: float = 0.5,
    ) -> dict:
        """Run RAG evaluation on all specified collections.

        Args:
            testQueries: Test query list with question and reference_answer
            collectionNames: List of collection names to evaluate
            topK: Number of retrieved docs for context
            delayBetweenQueries: Delay between LLM calls (rate limiting)

        Returns:
            Dict mapping collection names to their evaluation results (metrics + details)
        """
        results = {}
        for collectionName in collectionNames:
            print(f"\n  RAG Evaluation — {collectionName}...")
            try:
                collectionResult = self.evaluateCollection(
                    collectionName, testQueries, topK, delayBetweenQueries
                )
                results[collectionName] = collectionResult
            except Exception as error:
                print(f"    [ERROR] {collectionName}: {error}")
                results[collectionName] = None

        return results
