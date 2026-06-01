import re

from src.domain.enum import EntityType

REGEX_PATTERNS: dict[EntityType, re.Pattern] = {
    EntityType.ANNOTATION: re.compile(r'@[A-Z][a-zA-Z]+(?:\([^)]*\))?'),
    EntityType.CONFIG_KEY: re.compile(r'(?:spring|server|management|logging)\.[a-z][a-z0-9._-]+'),
    EntityType.CLASS_NAME: re.compile(
        r'\b[A-Z][a-z]+(?:[A-Z][a-z]+){1,}'
        r'(?:Repository|Service|Controller|Factory|Builder|Handler|Adapter|'
        r'Listener|Interceptor|Filter|Resolver|Converter|Mapper|Provider|'
        r'Manager|Exception|Configuration|Properties|Client|Template|Processor)\b'
    ),
    EntityType.EXCEPTION: re.compile(r'\b[A-Z][a-zA-Z]*Exception\b'),
    EntityType.DEPENDENCY: re.compile(r'spring-(?:boot|cloud|data|security)-[a-z-]+'),
}


class RegexExtractor:
    """Extracts domain entities using regex patterns as a fallback for EntityRuler misses."""

    def extract(self, text: str) -> list[dict]:
        entities: list[dict] = []
        seenSpans: set[tuple[str, str, int]] = set()

        for entityType, pattern in REGEX_PATTERNS.items():
            for match in pattern.finditer(text):
                spanKey = (entityType.value, match.group(), match.start())
                if spanKey not in seenSpans:
                    seenSpans.add(spanKey)
                    entities.append({
                        "text": match.group(),
                        "label": entityType.value,
                        "start": match.start(),
                        "end": match.end(),
                    })

        return entities
