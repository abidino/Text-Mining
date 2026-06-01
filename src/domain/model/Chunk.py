from dataclasses import dataclass, asdict


@dataclass
class Chunk:
    id: str
    sourceFile: str
    sourceProject: str
    headingHierarchy: list[str]
    text: str
    codeBlocks: list[str]
    tokenCount: int
    headingDepth: int

    def toDict(self) -> dict:
        return asdict(self)

    @classmethod
    def fromDict(cls, data: dict) -> "Chunk":
        fieldMapping = {
            "id": "id",
            "source_file": "sourceFile",
            "source_project": "sourceProject",
            "heading_hierarchy": "headingHierarchy",
            "text": "text",
            "code_blocks": "codeBlocks",
            "token_count": "tokenCount",
            "heading_depth": "headingDepth",
        }
        constructorArgs = {}
        for jsonKey, fieldName in fieldMapping.items():
            if jsonKey in data:
                constructorArgs[fieldName] = data[jsonKey]
            elif fieldName in data:
                constructorArgs[fieldName] = data[fieldName]
        return cls(**constructorArgs)
