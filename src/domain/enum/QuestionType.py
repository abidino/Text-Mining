from enum import Enum


class QuestionType(str, Enum):
    CONCEPTUAL = "conceptual"
    PROCEDURAL = "procedural"
    DIAGNOSTIC = "diagnostic"
    COMPARATIVE = "comparative"
