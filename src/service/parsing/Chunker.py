import re


class Chunker:
    """Splits section text into token-bounded chunks using paragraph then sentence fallback."""

    def __init__(self, maxTokens: int = 512):
        self.maxTokens = maxTokens

    def chunk(self, text: str) -> list[str]:
        if self.estimateTokenCount(text) <= self.maxTokens:
            return [text]

        paragraphs = re.split(r'\n\n+', text)
        chunks: list[str] = []
        currentParts: list[str] = []
        currentTokenCount = 0

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            paragraphTokenCount = self.estimateTokenCount(paragraph)

            if paragraphTokenCount > self.maxTokens:
                if currentParts:
                    chunks.append("\n\n".join(currentParts))
                    currentParts = []
                    currentTokenCount = 0
                sentenceChunks = self.splitBySentences(paragraph)
                chunks.extend(sentenceChunks)
                continue

            if currentTokenCount + paragraphTokenCount > self.maxTokens and currentParts:
                chunks.append("\n\n".join(currentParts))
                currentParts = [paragraph]
                currentTokenCount = paragraphTokenCount
            else:
                currentParts.append(paragraph)
                currentTokenCount = currentTokenCount + paragraphTokenCount

        if currentParts:
            chunks.append("\n\n".join(currentParts))

        if chunks:
            return chunks
        else:
            return [text]

    def splitBySentences(self, text: str) -> list[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks: list[str] = []
        currentSentences: list[str] = []
        currentTokenCount = 0

        for sentence in sentences:
            sentenceTokenCount = self.estimateTokenCount(sentence)
            if currentTokenCount + sentenceTokenCount > self.maxTokens and currentSentences:
                chunks.append(" ".join(currentSentences))
                currentSentences = [sentence]
                currentTokenCount = sentenceTokenCount
            else:
                currentSentences.append(sentence)
                currentTokenCount = currentTokenCount + sentenceTokenCount

        if currentSentences:
            chunks.append(" ".join(currentSentences))
        return chunks

    @staticmethod
    def estimateTokenCount(text: str) -> int:
        return len(text) // 4
