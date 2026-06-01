from pathlib import Path

from src.domain.model import Chunk
from src.infrastructure.config import PipelineConfig
from .AsciidocCleaner import AsciidocCleaner
from .HeadingSplitter import HeadingSplitter
from .Chunker import Chunker


class DocumentParsingService:
    """Orchestrates the full document parsing pipeline: clean -> split -> chunk."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.cleaner = AsciidocCleaner()
        self.splitter = HeadingSplitter()
        self.chunker = Chunker(maxTokens=config.maxChunkTokens)

    def parseAllDocuments(self) -> list[Chunk]:
        allChunks: list[Chunk] = []

        for projectName in self.config.springProjects:
            projectDirectory = self.config.dataRawDirectory / projectName
            asciidocFiles = list(projectDirectory.rglob("*.adoc"))
            print(f"[{projectName}] Found {len(asciidocFiles)} .adoc files")

            for filePath in asciidocFiles:
                chunksFromFile = self.parseSingleFile(filePath, projectName)
                allChunks.extend(chunksFromFile)

        print(f"\nTotal chunks: {len(allChunks)}")
        return allChunks

    def parseSingleFile(self, filePath: Path, projectName: str) -> list[Chunk]:
        try:
            rawText = filePath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            return []

        if len(rawText) < self.config.minFileCharacters:
            return []

        textWithoutCode, codeBlocks = self.cleaner.extractCodeBlocks(rawText)
        cleanedText = self.cleaner.clean(textWithoutCode)
        sections = self.splitter.split(cleanedText)

        chunks: list[Chunk] = []

        for sectionIndex, section in enumerate(sections):
            sectionText = section["text"]
            if not sectionText.strip():
                continue
            if len(sectionText.strip()) < self.config.minChunkCharacters:
                continue

            textChunks = self.chunker.chunk(sectionText)
            sectionCodeBlocks = codeBlocks if sectionIndex == 0 else []

            for chunkIndex, chunkText in enumerate(textChunks):
                chunkId = f"{projectName}__{filePath.stem}__s{sectionIndex}_c{chunkIndex}"
                chunkCodeBlocks = sectionCodeBlocks if chunkIndex == 0 else []
                chunk = Chunk(
                    id=chunkId,
                    sourceFile=filePath.name,
                    sourceProject=projectName,
                    headingHierarchy=section["hierarchy"],
                    text=chunkText,
                    codeBlocks=chunkCodeBlocks,
                    tokenCount=len(chunkText) // 4,
                    headingDepth=section["depth"],
                )
                chunks.append(chunk)

        return chunks
