import json
import random
from pathlib import Path

import numpy as np
from sqlalchemy import func, select

from app.core.db import engine
from app.core.vector_store import Chunk

DATA_DIR = Path("data/processed")
SPLIT = "train"
SAMPLE_SIZE = 200


def main():
    with open(DATA_DIR / f"ids_{SPLIT}.json", encoding="utf-8") as f:
        ids = json.load(f)
    vectors = np.load(DATA_DIR / f"embeddings_{SPLIT}.npy")

    bad = 0
    with engine.connect() as conn:
        count = conn.execute(select(func.count()).select_from(Chunk)).scalar()
        for i in random.sample(range(len(ids)), SAMPLE_SIZE):
            query = select(Chunk.embedding).where(Chunk.chunk_id == ids[i])
            stored = conn.execute(query).scalar()
            if stored is None or not np.allclose(stored, vectors[i], atol=1e-6):
                bad += 1

    print(f"rows: {count}, expected: {len(ids)}, bad vectors: {bad}/{SAMPLE_SIZE}")
    if count != len(ids) or bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
