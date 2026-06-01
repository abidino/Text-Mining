import re


PATTERNS_TO_REMOVE = [
    r'include::[^\]]*\]',
    r'ifdef::[^\]]*\]',
    r'ifndef::[^\]]*\]',
    r'endif::[^\]]*\]',
    r'ifeval::[^\]]*\]',
    r'xref:[^\[]*\[[^\]]*\]',
    r'\[\[.*?\]\]',
    r':!?[a-zA-Z_-]+!?:.*$',
    r'^\[(?:NOTE|TIP|WARNING|IMPORTANT|CAUTION)\]',
    r'^\.\S+',
    r'^====*\s*$',
    r'^----*\s*$',
    r'^\*{4,}\s*$',
    r'^\|===.*$',
    r'^image::[^\]]*\]',
    r'^video::[^\]]*\]',
    r'^\[source[^\]]*\]',
    r'^\[%.*?\]',
    r'^\[#.*?\]',
]

INLINE_MARKUP_REPLACEMENTS = [
    (r'`([^`]+)`', r'\1'),
    (r'\*\*([^*]+)\*\*', r'\1'),
    (r'\*([^*]+)\*', r'\1'),
    (r'_([^_]+)_', r'\1'),
    (r'<<([^,>]+)[^>]*>>', r'\1'),
    (r'link:[^\[]*\[([^\]]*)\]', r'\1'),
    (r'https?://\S+\[([^\]]*)\]', r'\1'),
    # javadoc with Asciidoc variables like {url-lombok-javadoc} → remove entirely
    (r'javadoc:\{[^}]+\}[^\s\[]*\[[^\]]*\]', r''),
    # javadoc references → extract the identifier part
    (r'javadoc:([^\s\[]+)\[[^\]]*\]', r'\1'),
]

CODE_BLOCK_PATTERN = re.compile(
    r'(?:^\[source[^\]]*\]\n)?^----\s*\n(.*?)^----\s*$',
    re.MULTILINE | re.DOTALL,
)


class AsciidocCleaner:
    """Removes Asciidoc markup from raw text and extracts code blocks."""

    def extractCodeBlocks(self, text: str) -> tuple[str, list[str]]:
        codeBlocks: list[str] = []

        def replacer(match: re.Match) -> str:
            codeContent = match.group(1).strip()
            if codeContent:
                codeBlocks.append(codeContent)
            return "\n"

        cleanedText = CODE_BLOCK_PATTERN.sub(replacer, text)
        return cleanedText, codeBlocks

    def clean(self, text: str) -> str:
        lines = text.split("\n")
        cleanedLines = []

        for line in lines:
            shouldRemove = False
            for pattern in PATTERNS_TO_REMOVE:
                if re.match(pattern, line, re.MULTILINE):
                    shouldRemove = True
                    break
            if not shouldRemove:
                cleanedLines.append(line)

        result = "\n".join(cleanedLines)

        for pattern, replacement in INLINE_MARKUP_REPLACEMENTS:
            result = re.sub(pattern, replacement, result)

        result = re.sub(r'\n{3,}', '\n\n', result)
        return result.strip()
