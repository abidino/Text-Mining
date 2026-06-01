from dataclasses import dataclass

from src.domain.enum import EntityType


@dataclass
class Entity:
    text: str
    label: EntityType
    startPosition: int
    endPosition: int
