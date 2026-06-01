from dataclasses import dataclass, field, asdict

from .Chunk import Chunk


@dataclass
class EnrichedChunk(Chunk):
    entities: list[dict] = field(default_factory=list)
    entityCount: int = 0
    entityDensity: float = 0.0
    entityTypes: dict[str, int] = field(default_factory=dict)
    tfidfImportance: float = 0.0
    tfidfNorm: float = 0.0
    entityDensityNorm: float = 0.0
    qualityScore: float = 0.0
    topicId: int = -1
    topicKeywords: list[str] = field(default_factory=list)

    def toDict(self) -> dict:
        return asdict(self)

    @classmethod
    def fromDict(cls, data: dict) -> "EnrichedChunk":
        fieldMapping = {
            "id": "id",
            "source_file": "sourceFile",
            "source_project": "sourceProject",
            "heading_hierarchy": "headingHierarchy",
            "text": "text",
            "code_blocks": "codeBlocks",
            "token_count": "tokenCount",
            "heading_depth": "headingDepth",
            "entities": "entities",
            "entity_count": "entityCount",
            "entity_density": "entityDensity",
            "entity_types": "entityTypes",
            "tfidf_importance": "tfidfImportance",
            "tfidf_norm": "tfidfNorm",
            "entity_density_norm": "entityDensityNorm",
            "quality_score": "qualityScore",
            "topic_id": "topicId",
            "topic_keywords": "topicKeywords",
        }
        constructorArgs = {}
        for jsonKey, fieldName in fieldMapping.items():
            if jsonKey in data:
                constructorArgs[fieldName] = data[jsonKey]
            elif fieldName in data:
                constructorArgs[fieldName] = data[fieldName]
        return cls(**constructorArgs)
