import json
from pathlib import Path

import numpy as np
from sqlalchemy.dialects.postgresql import insert

from app.core.db import engine
from app.core.vector_store import Chunk

DATA_DIR = Path("data/processed")
SPLIT = "train"
BATCH_SIZE = 1000


def load_data():
    with open(DATA_DIR / f"chunks_{SPLIT}.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    with open(DATA_DIR / f"ids_{SPLIT}.json", encoding="utf-8") as f:
        ids = json.load(f)
    vectors = np.load(DATA_DIR / f"embeddings_{SPLIT}.npy")
    return chunks, ids, vectors


def check_alignment(chunks, ids, vectors):
    if not (len(chunks) == len(ids) == len(vectors)):
        raise ValueError(
            f"Length mismatch: {len(chunks)} chunks, {len(ids)} ids, {len(vectors)} vectors"
        )
    for i, (chunk, chunk_id) in enumerate(zip(chunks, ids)):
        if chunk["chunk_id"] != chunk_id:
            raise ValueError(
                f"Order mismatch at {i}: {chunk['chunk_id']} != {chunk_id}"
            )


def upsert_batch(conn, rows):
    stmt = insert(Chunk).values(rows)
    updates = {
        column.name: stmt.excluded[column.name]
        for column in Chunk.__table__.columns
        if column.name != "chunk_id"
    }
    stmt = stmt.on_conflict_do_update(index_elements=["chunk_id"], set_=updates)
    conn.execute(stmt)


def main():
    chunks, ids, vectors = load_data()
    check_alignment(chunks, ids, vectors)

    total = len(chunks)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        rows = [{**chunks[i], "embedding": vectors[i]} for i in range(start, end)]
        with engine.begin() as conn:
            upsert_batch(conn, rows)
        print(f"{end}/{total} rows done")


if __name__ == "__main__":
    main()
