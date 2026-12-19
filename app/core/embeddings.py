"""Embedding helpers shared by the Phase 4 scripts and the later retrieval code.

Pure NumPy on purpose: no torch import and no model loading here, so the module
imports instantly and every function can be tested with tiny hand-made vectors.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

EMBEDDING_DIM = 384
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
UNIT_TOLERANCE = 1e-3

FloatMatrix = NDArray[np.float32]
FloatVector = NDArray[np.float32]


def add_query_prefix(question: str) -> str:
    """Prepend the instruction bge-small-en-v1.5 expects on search queries.

    Questions get the prefix. Stored chunks do NOT, which matches how
    embed_chunks.py embedded them.
    """
    return QUERY_PREFIX + question.strip()


def normalize_rows(matrix: FloatMatrix) -> FloatMatrix:
    """Scale every row to length 1. All-zero rows stay zero (no NaN)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    return (matrix / safe_norms).astype(np.float32)


def is_normalized(matrix: FloatMatrix, tolerance: float = 1e-3) -> bool:
    """True when every row has length 1, give or take the tolerance."""
    norms = np.linalg.norm(matrix, axis=1)
    return bool(np.all(np.abs(norms - 1.0) <= tolerance))


def validate_index(
    embeddings: FloatMatrix,
    ids: list[str],
    expected_dim: int = EMBEDDING_DIM,
) -> None:
    """Raise ValueError if the embeddings and ids cannot be trusted together."""
    if embeddings.ndim != 2:
        raise ValueError(
            f"embeddings must be 2-D (rows x dimensions), got {embeddings.ndim}-D"
        )
    rows, dims = embeddings.shape
    if dims != expected_dim:
        raise ValueError(f"expected dimension {expected_dim}, got {dims}")
    if rows != len(ids):
        raise ValueError(f"{rows} embedding rows but {len(ids)} ids")
    if len(set(ids)) != len(ids):
        raise ValueError("ids contain duplicates")
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings contain NaN or infinite values")


def top_k(
    embeddings: FloatMatrix,
    query: FloatVector,
    k: int,
) -> list[tuple[int, float]]:
    """Return the k best (row_index, score) pairs, best first.

    Assumes unit-length vectors, so the dot product equals cosine similarity.
    Equal scores are ordered by row index. If a tie straddles the k-th place,
    which tied row gets cut is not defined.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got {embeddings.ndim}-D")
    if query.shape != (embeddings.shape[1],):
        raise ValueError(
            f"query shape {query.shape} does not match dimension {embeddings.shape[1]}"
        )
    if abs(float(np.linalg.norm(query)) - 1.0) > UNIT_TOLERANCE:
        raise ValueError("query must have unit length; normalise it first")

    scores = embeddings @ query
    if scores.size == 0:
        return []
    k = min(k, scores.shape[0])
    best = np.argpartition(-scores, k - 1)[:k]
    order = np.lexsort((best, -scores[best]))
    best = best[order]
    return [(int(row), float(scores[row])) for row in best]
