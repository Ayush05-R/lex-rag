from app.core.llm import generate
from app.core.retriever import RetrievedChunk, retrieve

MIN_SCORE = 0.6
NO_ANSWER = "I could not find this in the indexed judgments."

PROMPT = """You are a legal research assistant for Indian case law.
The sources are excerpts from court judgments. Because of a scanning error,
the word "number" often means "not" or "no".

Write a short answer to the question using ONLY the sources, citing them like [1].
If the sources answer only part of it, give that part and say what is missing.
Only if none of the sources relates to the question, reply: {no_answer}

Sources:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks, start=1))
    return PROMPT.format(no_answer=NO_ANSWER, context=context, question=question)


def answer(question: str, provider: str = "auto") -> tuple[str, list[RetrievedChunk]]:
    chunks = [c for c in retrieve(question) if c.score >= MIN_SCORE]
    if not chunks:
        return NO_ANSWER, []
    return generate(build_prompt(question, chunks), provider), chunks
