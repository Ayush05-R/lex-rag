import sys
import time

from sentence_transformers import SentenceTransformer
from sqlalchemy import select, text

from app.core.db import engine
from app.core.embeddings import MODEL_NAME, add_query_prefix
from app.core.vector_store import Chunk

TOP_K = 5


def timed_search(conn, query, label):
    conn.execute(query).all()  # warm-up run, not timed
    start = time.perf_counter()
    results = conn.execute(query).all()
    print(f"{label}: {time.perf_counter() - start:.3f}s")
    return results


def main():
    question = sys.argv[1]
    model = SentenceTransformer(MODEL_NAME)
    vector = model.encode(add_query_prefix(question), normalize_embeddings=True)

    distance = Chunk.embedding.cosine_distance(vector)
    query = select(Chunk.chunk_id, Chunk.text, distance).order_by(distance).limit(TOP_K)

    with engine.connect() as conn:
        approx = timed_search(conn, query, "with index")
        conn.execute(text("SET enable_indexscan = off"))
        exact = timed_search(conn, query, "without index")

    shared = {row[0] for row in approx} & {row[0] for row in exact}
    print(f"index found {len(shared)}/{TOP_K} of the true top results")

    for chunk_id, chunk_text, dist in approx:
        print(f"\n{chunk_id}  score={1 - dist:.4f}\n{chunk_text[:300]}")


if __name__ == "__main__":
    main()
