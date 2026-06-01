from dataclasses import dataclass

from src.infrastructure.repository import VectorStoreRepository


@dataclass
class RetrievalMetrics:
    hitAtOne: float
    hitAtThree: float
    hitAtFive: float
    meanReciprocalRank: float
    totalQueries: int

    def toDict(self) -> dict:
        return {
            "hit@1": round(self.hitAtOne, 4),
            "hit@3": round(self.hitAtThree, 4),
            "hit@5": round(self.hitAtFive, 4),
            "mrr": round(self.meanReciprocalRank, 4),
            "total_queries": self.totalQueries,
        }


class RetrievalEvaluationService:
    """Evaluates retrieval quality using test queries with known relevant sources."""

    def __init__(self, vectorStoreRepository: VectorStoreRepository):
        self.vectorStoreRepository = vectorStoreRepository

    def evaluate(self, collectionName: str, testQueries: list[dict], topK: int = 5) -> RetrievalMetrics:
        """Evaluate retrieval metrics (Hit@K, MRR)."""
        hitsAtOne = 0
        hitsAtThree = 0
        hitsAtFive = 0
        reciprocalRanks = []

        for testQuery in testQueries:
            question = testQuery["question"]
            relevantIds = set(testQuery.get("relevant_ids", []))
            relevantProject = testQuery.get("source_project", "")

            results = self.vectorStoreRepository.query(collectionName, [question], numberOfResults=topK)

            retrievedIds = results["ids"][0] if results["ids"] else []
            retrievedMetadatas = results["metadatas"][0] if results["metadatas"] else []

            foundRank = None
            for rank, (retrievedId, metadata) in enumerate(zip(retrievedIds, retrievedMetadatas), 1):
                isRelevant = False

                if relevantIds and retrievedId in relevantIds:
                    isRelevant = True
                elif relevantIds and metadata.get("chunk_id", "") in relevantIds:
                    isRelevant = True
                elif not relevantIds and metadata.get("source_project", "") == relevantProject:
                    isRelevant = True

                if isRelevant and foundRank is None:
                    foundRank = rank

            if foundRank is not None:
                if foundRank <= 1:
                    hitsAtOne = hitsAtOne + 1
                if foundRank <= 3:
                    hitsAtThree = hitsAtThree + 1
                if foundRank <= 5:
                    hitsAtFive = hitsAtFive + 1
                reciprocalRanks.append(1.0 / foundRank)
            else:
                reciprocalRanks.append(0.0)

        numberOfQueries = len(testQueries)
        if numberOfQueries == 0:
            return RetrievalMetrics(hitAtOne=0, hitAtThree=0, hitAtFive=0, meanReciprocalRank=0, totalQueries=0)

        return RetrievalMetrics(
            hitAtOne=hitsAtOne / numberOfQueries,
            hitAtThree=hitsAtThree / numberOfQueries,
            hitAtFive=hitsAtFive / numberOfQueries,
            meanReciprocalRank=sum(reciprocalRanks) / numberOfQueries,
            totalQueries=numberOfQueries,
        )

    def runFullAblation(self, testQueries: list[dict], collectionNames: list[str], topK: int = 5) -> dict:
        """Run retrieval evaluation on all available collections.

        Args:
            testQueries: List of test query dicts with question, source_project, relevant_ids
            collectionNames: List of collection names to evaluate (e.g., e1_raw_chunks, e2_text_mining_only, ...)
            topK: Number of results to retrieve per query

        Returns:
            Dict mapping collection names to their RetrievalMetrics.toDict()
        """
        results = {}
        for collectionName in collectionNames:
            print(f"\n  Evaluating {collectionName}...")
            try:
                metrics = self.evaluate(collectionName, testQueries, topK)
                results[collectionName] = metrics.toDict()
                print(f"    Hit@1={metrics.hitAtOne:.3f}, Hit@3={metrics.hitAtThree:.3f}, MRR={metrics.meanReciprocalRank:.3f}")
            except Exception as error:
                print(f"    [ERROR] {collectionName}: {error}")
                results[collectionName] = None

        return results
