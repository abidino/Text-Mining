from src.domain.enum import QuestionType

PROMPT_TEMPLATES: dict[QuestionType, str] = {
    QuestionType.CONCEPTUAL: """Given the following technical context, generate ONE question-answer pair about the conceptual understanding of a Spring Framework component.

Context:
{context}

Generate ONLY a valid JSON object (no markdown, no explanation) with exactly these fields:
{{
  "type": "conceptual",
  "question": "What is...",
  "answer": "..."
}}

Question should start with "What is", "What are", "What does" and ask about meaning/purpose.
Answer should be 1-2 sentences explaining the concept.
Output only the JSON object.""",

    QuestionType.PROCEDURAL: """Given the following technical context, generate ONE question-answer pair about the procedural aspect (how to do something) in Spring Framework.

Context:
{context}

Generate ONLY a valid JSON object (no markdown, no explanation) with exactly these fields:
{{
  "type": "procedural",
  "question": "How do you...",
  "answer": "..."
}}

Question should start with "How do you", "How can you", "How to" and ask about steps/implementation.
Answer should explain the steps (2-3 sentences).
Output only the JSON object.""",

    QuestionType.DIAGNOSTIC: """Given the following technical context, generate ONE question-answer pair about diagnosing/troubleshooting a Spring Framework issue.

Context:
{context}

Generate ONLY a valid JSON object (no markdown, no explanation) with exactly these fields:
{{
  "type": "diagnostic",
  "question": "Why does...",
  "answer": "..."
}}

Question should start with "Why does", "Why would", "What causes" and ask about error causes/issues.
Answer should explain the cause and solution (2-3 sentences).
Output only the JSON object.""",

    QuestionType.COMPARATIVE: """Given the following technical context, generate ONE question-answer pair about comparing two approaches or components in Spring Framework.

Context:
{context}

Generate ONLY a valid JSON object (no markdown, no explanation) with exactly these fields:
{{
  "type": "comparative",
  "question": "When should you...",
  "answer": "..."
}}

Question should start with "When should", "Which should", "What is the difference between" and compare options.
Answer should explain the differences/tradeoffs (2-3 sentences).
Output only the JSON object.""",
}
