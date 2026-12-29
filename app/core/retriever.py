from dataclasses import dataclass
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sqlalchemy import select

from app.core.db import engine
from app.core.embeddings import MODEL_NAME, add_query_prefix
from app.core.vector_store import Chunk

DEFAULT_K = 5


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME, device="cpu")


def retrieve(question: str, k: int = DEFAULT_K) -> list[RetrievedChunk]:
    if not question.strip():
        raise ValueError("question must not be empty")

    vector = get_model().encode(add_query_prefix(question), normalize_embeddings=True)
    distance = Chunk.embedding.cosine_distance(vector)
    query = select(Chunk.chunk_id, Chunk.text, distance).order_by(distance).limit(k)

    with engine.connect() as conn:
        rows = conn.execute(query).all()

    return [RetrievedChunk(cid, text, 1 - dist) for cid, text, dist in rows]
