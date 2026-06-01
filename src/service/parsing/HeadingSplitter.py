import re

HEADING_PATTERN = re.compile(r'^(={1,5})\s+(.+)$', re.MULTILINE)


class HeadingSplitter:
    """Splits cleaned Asciidoc text into sections based on heading hierarchy."""

    def split(self, text: str) -> list[dict]:
        headings = self.parseHeadings(text)

        if not headings:
            return [{"hierarchy": [], "text": text, "depth": 0}]

        sections = []
        hierarchyMap: dict[int, str] = {}

        firstHeadingPosition = headings[0][2]
        preHeadingContent = text[:firstHeadingPosition].strip()
        if preHeadingContent and len(preHeadingContent) > 30:
            sections.append({"hierarchy": [], "text": preHeadingContent, "depth": 0})

        for index, (depth, title, position) in enumerate(headings):
            if index + 1 < len(headings):
                endPosition = headings[index + 1][2]
            else:
                endPosition = len(text)

            sectionText = text[position:endPosition]
            sectionText = HEADING_PATTERN.sub("", sectionText, count=1).strip()

            hierarchyMap[depth] = title
            keysToRemove = [depthKey for depthKey in hierarchyMap.keys() if depthKey > depth]
            for keyToRemove in keysToRemove:
                del hierarchyMap[keyToRemove]

            currentHierarchy = [hierarchyMap[depthKey] for depthKey in sorted(hierarchyMap.keys())]

            if sectionText:
                sections.append({
                    "hierarchy": currentHierarchy.copy(),
                    "text": sectionText,
                    "depth": depth,
                })

        return sections

    @staticmethod
    def parseHeadings(text: str) -> list[tuple[int, str, int]]:
        return [
            (len(match.group(1)), match.group(2).strip(), match.start())
            for match in HEADING_PATTERN.finditer(text)
        ]
