import json
from typing import Optional


class ResponseParser:
    """Parses LLM JSON responses with fallback extraction."""

    @staticmethod
    def parse(responseText: str) -> Optional[dict]:
        try:
            startIndex = responseText.find("{")
            endIndex = responseText.rfind("}") + 1
            if startIndex != -1 and endIndex > startIndex:
                jsonString = responseText[startIndex:endIndex]
                return json.loads(jsonString)
        except (json.JSONDecodeError, ValueError):
            pass
        return None

    @staticmethod
    def validate(qaPair: dict) -> bool:
        hasQuestion = "question" in qaPair
        hasAnswer = "answer" in qaPair
        return hasQuestion and hasAnswer
