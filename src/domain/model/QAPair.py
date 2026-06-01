from dataclasses import dataclass, field, asdict

from src.domain.enum import QuestionType


@dataclass
class QAPair:
    chunkId: str
    question: str
    answer: str
    questionType: QuestionType
    sourceFile: str
    sourceProject: str
    topicId: int = -1
    topicKeywords: list[str] = field(default_factory=list)

    def toDict(self) -> dict:
        result = asdict(self)
        result["type"] = result.pop("questionType")
        result["chunk_id"] = result.pop("chunkId")
        result["source_file"] = result.pop("sourceFile")
        result["source_project"] = result.pop("sourceProject")
        result["topic_id"] = result.pop("topicId")
        result["topic_keywords"] = result.pop("topicKeywords")
        return result

    @classmethod
    def fromDict(cls, data: dict) -> "QAPair":
        questionType = data.get("type", data.get("questionType", "conceptual"))
        return cls(
            chunkId=data.get("chunk_id", data.get("chunkId", "")),
            question=data["question"],
            answer=data["answer"],
            questionType=questionType,
            sourceFile=data.get("source_file", data.get("sourceFile", "")),
            sourceProject=data.get("source_project", data.get("sourceProject", "")),
            topicId=data.get("topic_id", data.get("topicId", -1)),
            topicKeywords=data.get("topic_keywords", data.get("topicKeywords", [])),
        )
