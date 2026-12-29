import httpx

from app.core import llm


def test_falls_back_to_local(monkeypatch):
    def broken(prompt):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(llm, "generate_openrouter", broken)
    monkeypatch.setattr(llm, "generate_local", lambda p: "local answer")

    assert llm.generate("hi") == "local answer"
