import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    projectRoot: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent.parent)

    @property
    def dataRawDirectory(self) -> Path:
        return self.projectRoot / "data" / "raw"

    @property
    def dataProcessedDirectory(self) -> Path:
        return self.projectRoot / "data" / "processed"

    # Parsing
    maxChunkTokens: int = 512
    minChunkCharacters: int = 30
    minFileCharacters: int = 100

    # NER / Quality
    qualityAlpha: float = 0.6
    qualityBeta: float = 0.4
    qualityPercentileThreshold: float = 20.0
    minTokenCount: int = 50
    maxTokenCount: int = 2000

    # Topic modeling
    numberOfTopics: int = 15
    minTopicSize: int = 10

    # QA Generation — LLM provider for generating QA pairs
    # Supports: "ollama" (local) or "openai" (OpenAI-compatible proxy)
    qaProvider: str = field(
        default_factory=lambda: os.getenv("QA_PROVIDER", "ollama")
    )
    qaBaseUrl: str = field(
        default_factory=lambda: os.getenv("QA_BASE_URL", "http://localhost:11434")
    )
    qaModel: str = field(
        default_factory=lambda: os.getenv("QA_MODEL", "qwen3:8b")
    )
    qaTemperature: float = 0.7
    qaTimeout: int = 120
    qaMaxRetries: int = 3
    qaDelayBetweenCalls: float = 0.2

    # RAG Evaluation — always uses Ollama with a small model
    evalProvider: str = field(
        default_factory=lambda: os.getenv("EVAL_PROVIDER", "ollama")
    )
    evalBaseUrl: str = field(
        default_factory=lambda: os.getenv("EVAL_BASE_URL", "http://localhost:11434")
    )
    evalModel: str = field(
        default_factory=lambda: os.getenv("EVAL_MODEL", "gemma3:270m")
    )
    evalTimeout: int = 120

    # Spring projects to parse
    springProjects: tuple[str, ...] = ("spring-boot", "spring-data-jpa", "spring-cloud-gateway")
