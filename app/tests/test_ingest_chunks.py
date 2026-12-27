import pytest
from sqlalchemy.dialects import postgresql

from data.scripts.ingest_chunks import check_alignment, upsert_batch


def make_chunks(*ids):
    return [{"chunk_id": i} for i in ids]


class FakeConnection:
    """Records the statement instead of sending it to a database."""

    def __init__(self):
        self.statements = []

    def execute(self, statement):
        self.statements.append(statement)


def test_alignment_passes_when_everything_matches():
    check_alignment(make_chunks("a", "b"), ["a", "b"], [[0.1], [0.2]])


@pytest.mark.parametrize(
    ("ids", "vectors"),
    [
        (["a"], [[0.1], [0.2]]),
        (["a", "b"], [[0.1]]),
    ],
)
def test_alignment_rejects_length_mismatch(ids, vectors):
    with pytest.raises(ValueError, match="Length mismatch"):
        check_alignment(make_chunks("a", "b"), ids, vectors)


def test_alignment_rejects_swapped_ids():
    with pytest.raises(ValueError, match="Order mismatch at 0"):
        check_alignment(make_chunks("a", "b"), ["b", "a"], [[0.1], [0.2]])


def test_upsert_updates_every_column_except_the_key():
    row = {
        "chunk_id": "d_c000",
        "doc_id": "d",
        "chunk_index": 0,
        "text": "bail",
        "token_count": 1,
        "embedding": [0.0] * 384,
    }
    conn = FakeConnection()

    upsert_batch(conn, [row])

    assert len(conn.statements) == 1
    sql = str(conn.statements[0].compile(dialect=postgresql.dialect()))
    assert "ON CONFLICT (chunk_id) DO UPDATE" in sql
    update_part = sql.split("DO UPDATE SET")[1]
    for column in ("doc_id", "chunk_index", "text", "token_count", "embedding"):
        assert f"{column} = excluded.{column}" in update_part
    assert "chunk_id =" not in update_part
