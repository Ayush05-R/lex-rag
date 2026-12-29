from app.core import rag_pipeline
from app.core.retriever import RetrievedChunk


def test_low_scores_skip_the_llm(monkeypatch):
    weak = [RetrievedChunk("c1", "pasta", 0.5)]
    monkeypatch.setattr(rag_pipeline, "retrieve", lambda q: weak)
    monkeypatch.setattr(rag_pipeline, "generate", lambda p: pytest_fail())

    assert rag_pipeline.answer("pasta?") == (rag_pipeline.NO_ANSWER, [])


def pytest_fail():
    raise AssertionError("LLM must not be called")


def test_prompt_numbers_the_sources():
    chunks = [RetrievedChunk("a", "first", 0.9), RetrievedChunk("b", "second", 0.8)]

    prompt = rag_pipeline.build_prompt("q?", chunks)

    assert "[1] first" in prompt
    assert "[2] second" in prompt
