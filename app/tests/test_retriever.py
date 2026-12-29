from unittest.mock import MagicMock

import pytest

from app.core import retriever


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_distance_becomes_score(monkeypatch):
    model = MagicMock()
    model.encode.return_value = [0.0] * 384
    engine = MagicMock()
    conn = engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.all.return_value = [("c1", "bail text", 0.2)]
    monkeypatch.setattr(retriever, "get_model", lambda: model)
    monkeypatch.setattr(retriever, "engine", engine)

    result = retriever.retrieve("bail")

    assert result[0].chunk_id == "c1"
    assert result[0].score == pytest.approx(0.8)
