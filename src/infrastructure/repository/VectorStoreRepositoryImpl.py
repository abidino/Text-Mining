import json
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .VectorStoreRepository import VectorStoreRepository


class VectorStoreRepositoryImpl(VectorStoreRepository):
    """ChromaDB implementation of VectorStoreRepository for 6-condition ablation experiments."""

    # Collection names for all 6 conditions
    COLLECTION_E1 = "e1_raw_chunks"
    COLLECTION_E2 = "e2_text_mining_only"
    COLLECTION_E3 = "e3_raw_qa_gpt4"
    COLLECTION_E4 = "e4_filtered_qa_gpt4"
    COLLECTION_E5 = "e5_raw_qa_llama"
    COLLECTION_E6 = "e6_filtered_qa_llama"

    def __init__(self, persistDirectory: Path):
        self.persistDirectory = persistDirectory
        self.persistDirectory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(persistDirectory),
            settings=Settings(anonymized_telemetry=False),
        )

    def buildChunkCollection(self, collectionName: str, chunksPath: Path) -> str:
        """Generic builder for chunk-based collections (E1, E2).
        Embeds raw chunk text directly — no QA transformation."""
        self._deleteIfExists(collectionName)

        collection = self.client.create_collection(
            name=collectionName,
            metadata={"hnsw:space": "cosine"},
        )

        with open(chunksPath) as file:
            allChunks = json.load(file)

        validChunks = [chunk for chunk in allChunks if 30 < len(chunk["text"]) < 50000]

        seenIds = set()
        deduplicatedChunks = []
        for chunk in validChunks:
            if chunk["id"] not in seenIds:
                seenIds.add(chunk["id"])
                deduplicatedChunks.append(chunk)

        batchSize = 200
        for batchStart in range(0, len(deduplicatedChunks), batchSize):
            batch = deduplicatedChunks[batchStart: batchStart + batchSize]
            collection.add(
                ids=[chunk["id"] for chunk in batch],
                documents=[chunk["text"] for chunk in batch],
                metadatas=[
                    {
                        "source_file": chunk["source_file"],
                        "source_project": chunk["source_project"],
                        "heading_depth": chunk.get("heading_depth", 0),
                    }
                    for chunk in batch
                ],
            )

        print(f"  {collectionName} collection built: {collection.count()} documents")
        return collectionName

    def buildQaCollection(self, collectionName: str, qaCorpusPath: Path) -> str:
        """Generic builder for QA-based collections (E3, E4, E5, E6).
        Embeds question+answer concatenated for fair comparison with chunk collections.
        Answer is also stored separately in metadata for LLM context."""
        self._deleteIfExists(collectionName)

        collection = self.client.create_collection(
            name=collectionName,
            metadata={"hnsw:space": "cosine"},
        )

        qaPairs = []
        with open(qaCorpusPath) as file:
            for line in file:
                strippedLine = line.strip()
                if strippedLine:
                    qaPairs.append(json.loads(strippedLine))

        batchSize = 200
        for batchStart in range(0, len(qaPairs), batchSize):
            batch = qaPairs[batchStart: batchStart + batchSize]
            collection.add(
                ids=[f"qa_{batchStart + index}" for index, _ in enumerate(batch)],
                documents=[f"{qaPair['question']}\n{qaPair['answer']}" for qaPair in batch],
                metadatas=[
                    {
                        "answer": qaPair["answer"],
                        "question": qaPair["question"],
                        "type": qaPair["type"],
                        "chunk_id": qaPair["chunk_id"],
                        "source_file": qaPair.get("source_file", "unknown"),
                        "source_project": qaPair["source_project"],
                        "topic_id": qaPair.get("topic_id", -1),
                    }
                    for qaPair in batch
                ],
            )

        print(f"  {collectionName} collection built: {collection.count()} documents")
        return collectionName

    def buildAllCollections(
        self,
        rawChunksPath: Path,
        filteredChunksPath: Path,
        qaCorpusFilteredGpt4Path: Path,
        qaCorpusRawGpt4Path: Path,
        qaCorpusRawLlamaPath: Path,
        qaCorpusFilteredLlamaPath: Path,
    ) -> dict:
        """Build all 6 experiment collections at once.

        Args:
            rawChunksPath: raw_chunks.json (1709 chunks, no text mining)
            filteredChunksPath: filtered_chunks.json (1184 chunks, text mining applied)
            qaCorpusFilteredGpt4Path: qa_corpus.jsonl (E4 — filtered + GPT-4.1)
            qaCorpusRawGpt4Path: qa_corpus_raw_gpt4.jsonl (E3 — raw + GPT-4.1)
            qaCorpusRawLlamaPath: qa_corpus_raw_llama.jsonl (E5 — raw + llama3.2)
            qaCorpusFilteredLlamaPath: qa_corpus_filtered_llama.jsonl (E6 — filtered + llama3.2)

        Returns:
            Dict mapping condition names to collection names.
        """
        print("\nBuilding all 6 ablation collections...")

        results = {}

        # E1: Ham chunks, no text mining, no QA
        results["E1"] = self.buildChunkCollection(self.COLLECTION_E1, rawChunksPath)

        # E2: Text mining applied (NER + quality filter), no QA
        results["E2"] = self.buildChunkCollection(self.COLLECTION_E2, filteredChunksPath)

        # E3: Raw chunks → QA with GPT-4.1 (no text mining)
        if qaCorpusRawGpt4Path.exists():
            results["E3"] = self.buildQaCollection(self.COLLECTION_E3, qaCorpusRawGpt4Path)
        else:
            print(f"  [SKIP] E3 — File not found: {qaCorpusRawGpt4Path}")

        # E4: Filtered chunks → QA with GPT-4.1 (text mining applied)
        if qaCorpusFilteredGpt4Path.exists():
            results["E4"] = self.buildQaCollection(self.COLLECTION_E4, qaCorpusFilteredGpt4Path)
        else:
            print(f"  [SKIP] E4 — File not found: {qaCorpusFilteredGpt4Path}")

        # E5: Raw chunks → QA with llama3.2 (no text mining, weaker model)
        if qaCorpusRawLlamaPath.exists():
            results["E5"] = self.buildQaCollection(self.COLLECTION_E5, qaCorpusRawLlamaPath)
        else:
            print(f"  [SKIP] E5 — File not found: {qaCorpusRawLlamaPath}")

        # E6: Filtered chunks → QA with llama3.2 (text mining applied, weaker model)
        if qaCorpusFilteredLlamaPath.exists():
            results["E6"] = self.buildQaCollection(self.COLLECTION_E6, qaCorpusFilteredLlamaPath)
        else:
            print(f"  [SKIP] E6 — File not found: {qaCorpusFilteredLlamaPath}")

        print(f"\nDone. Built {len(results)} collections: {list(results.keys())}")
        return results

    def getCollection(self, collectionName: str):
        return self.client.get_collection(collectionName)

    def query(self, collectionName: str, queryTexts: list[str], numberOfResults: int = 5) -> dict:
        collection = self.client.get_collection(collectionName)
        return collection.query(query_texts=queryTexts, n_results=numberOfResults)

    def _deleteIfExists(self, collectionName: str) -> None:
        existingCollections = [collection.name for collection in self.client.list_collections()]
        if collectionName in existingCollections:
            self.client.delete_collection(collectionName)
