import json
from pathlib import Path
from typing import Iterator


class FileRepository:
    """Repository for reading and writing JSON/JSONL files to disk."""

    @staticmethod
    def readJson(filePath: Path) -> list[dict]:
        with open(filePath, encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def writeJson(data: list[dict], filePath: Path) -> None:
        filePath.parent.mkdir(parents=True, exist_ok=True)
        with open(filePath, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    @staticmethod
    def readJsonLines(filePath: Path) -> list[dict]:
        items = []
        with open(filePath, encoding="utf-8") as file:
            for line in file:
                strippedLine = line.strip()
                if strippedLine:
                    items.append(json.loads(strippedLine))
        return items

    @staticmethod
    def streamJsonLines(filePath: Path) -> Iterator[dict]:
        with open(filePath, encoding="utf-8") as file:
            for line in file:
                strippedLine = line.strip()
                if strippedLine:
                    yield json.loads(strippedLine)

    @staticmethod
    def appendJsonLine(item: dict, filePath: Path) -> None:
        filePath.parent.mkdir(parents=True, exist_ok=True)
        with open(filePath, "a", encoding="utf-8") as file:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
            file.flush()

    @staticmethod
    def streamJsonArray(filePath: Path) -> Iterator[dict]:
        """Stream items from a JSON array file without loading all into RAM."""
        import ijson
        with open(filePath, "rb") as file:
            for item in ijson.items(file, "item"):
                yield item

    @staticmethod
    def countJsonArray(filePath: Path) -> int:
        """Count items in a JSON array without loading into RAM."""
        import ijson
        count = 0
        with open(filePath, "rb") as file:
            for _ in ijson.items(file, "item"):
                count = count + 1
        return count

    @staticmethod
    def countJsonLines(filePath: Path) -> int:
        if not filePath.exists():
            return 0
        count = 0
        with open(filePath, encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    count = count + 1
        return count
