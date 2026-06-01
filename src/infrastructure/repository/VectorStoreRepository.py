from abc import ABC, abstractmethod
from pathlib import Path


class VectorStoreRepository(ABC):
    """Abstract repository interface for vector store operations."""

    @abstractmethod
    def buildChunkCollection(self, collectionName: str, chunksPath: Path) -> str:
        """Build a chunk-based collection (embeds raw chunk text)."""
        pass

    @abstractmethod
    def buildQaCollection(self, collectionName: str, qaCorpusPath: Path) -> str:
        """Build a QA-based collection (embeds generated questions, answer in metadata)."""
        pass

    @abstractmethod
    def buildAllCollections(
        self,
        rawChunksPath: Path,
        filteredChunksPath: Path,
        qaCorpusFilteredGpt4Path: Path,
        qaCorpusRawGpt4Path: Path,
        qaCorpusRawLlamaPath: Path,
        qaCorpusFilteredLlamaPath: Path,
    ) -> dict:
        """Build all 6 experiment collections."""
        pass

    @abstractmethod
    def query(self, collectionName: str, queryTexts: list[str], numberOfResults: int = 5) -> dict:
        """Query a collection with text queries."""
        pass
