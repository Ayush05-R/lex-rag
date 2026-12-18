"""Phase 4 sanity check: does retrieval over the embeddings make sense?

Run from the repo root:
    uv run python -m data.scripts.sanity_retrieve
    uv run python -m data.scripts.sanity_retrieve "your own legal question"
    uv run python -m data.scripts.sanity_retrieve --split dev --k 3

Read-only: nothing is written to disk. Exit code 1 if the self-retrieval
check fails (ids and embeddings are misaligned).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from app.core.embeddings import (
    add_query_prefix,
    is_normalized,
    normalize_rows,
    top_k,
    validate_index,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

PROCESSED_DIR = Path("data/processed")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPLITS = ("train", "dev", "test")
DEFAULT_K = 5
PREVIEW_CHARS = 300
SELF_CHECK_SAMPLES = 5
SELF_CHECK_MIN_SCORE = 0.99
SEED = 42

QUESTIONS = [
    "When can a court condone delay in filing an appeal?",
    "What is the test for granting anticipatory bail?",
    "Dishonour of cheque under Section 138 of the Negotiable Instruments Act",
    "Burden of proof in a dowry death case",
]
OFF_TOPIC_CONTROL = "What is the best recipe for pasta carbonara?"


def load_index(split: str) -> tuple[NDArray[np.float32], list[str]]:
    """Load embeddings and ids for a split, and refuse to continue if they disagree."""
    embeddings_path = PROCESSED_DIR / f"embeddings_{split}.npy"
    ids_path = PROCESSED_DIR / f"ids_{split}.json"
    for path in (embeddings_path, ids_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run: uv run python -m data.scripts.embed_chunks {split}"
            )

    embeddings = np.load(embeddings_path)
    with ids_path.open(encoding="utf-8") as handle:
        ids: list[str] = json.load(handle)

    validate_index(embeddings, ids)
    if not is_normalized(embeddings):
        print(
            "WARNING: stored vectors are not unit length; normalising in memory.",
            file=sys.stderr,
        )
        embeddings = normalize_rows(embeddings)
    return embeddings, ids


def load_chunks(split: str, wanted: set[str]) -> dict[str, dict[str, Any]]:
    """Read chunks_<split>.jsonl once and keep only the wanted chunk_ids."""
    path = PROCESSED_DIR / f"chunks_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run build_chunks first.")

    found: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            chunk_id = record["chunk_id"]
            if chunk_id in wanted:
                found[chunk_id] = record
                if len(found) == len(wanted):
                    break

    missing = wanted - found.keys()
    if missing:
        raise KeyError(
            f"{len(missing)} chunk_ids missing from {path.name}, e.g. {next(iter(missing))}"
        )
    return found


def load_model() -> SentenceTransformer:
    """Load bge-small on the GPU when one is available, otherwise the CPU."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_NAME} on {device} ...")
    return SentenceTransformer(MODEL_NAME, device=device)


def encode(model: SentenceTransformer, texts: list[str]) -> NDArray[np.float32]:
    """Embed texts as unit-length float32 vectors (one row per text)."""
    vectors = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32, copy=False)


def preview(text: str) -> str:
    """Flatten whitespace and cut the text to a readable length."""
    flat = " ".join(text.split())
    if len(flat) <= PREVIEW_CHARS:
        return flat
    return flat[:PREVIEW_CHARS] + "..."


def self_retrieval_check(
    model: SentenceTransformer,
    embeddings: NDArray[np.float32],
    ids: list[str],
    split: str,
) -> bool:
    """Re-embed a few stored chunks; each must find itself as the #1 hit.

    This is the alignment test: row i of the .npy must belong to ids[i].
    """
    rng = random.Random(SEED)
    sample_rows = sorted(rng.sample(range(len(ids)), SELF_CHECK_SAMPLES))
    chunks = load_chunks(split, {ids[row] for row in sample_rows})
    texts = [chunks[ids[row]]["text"] for row in sample_rows]
    vectors = encode(model, texts)

    print("Self-retrieval check (each chunk should find itself):")
    all_passed = True
    for row, vector in zip(sample_rows, vectors):
        best_row, best_score = top_k(embeddings, vector, 1)[0]
        passed = best_row == row and best_score >= SELF_CHECK_MIN_SCORE
        all_passed = all_passed and passed
        status = "ok  " if passed else "FAIL"
        print(f"  {status} row {row}: best row {best_row}, score {best_score:.4f}")
    return all_passed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4 retrieval sanity check")
    parser.add_argument("question", nargs="?", help="your own question (optional)")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    embeddings, ids = load_index(args.split)
    print(f"Loaded {args.split}: {embeddings.shape[0]} vectors x {embeddings.shape[1]}")

    model = load_model()
    if not self_retrieval_check(model, embeddings, ids, args.split):
        print(
            "Self-retrieval FAILED: ids and embeddings look misaligned.",
            file=sys.stderr,
        )
        return 1

    questions = [args.question] if args.question else [*QUESTIONS, OFF_TOPIC_CONTROL]
    query_vectors = encode(model, [add_query_prefix(q) for q in questions])
    all_hits = [top_k(embeddings, vector, args.k) for vector in query_vectors]

    wanted = {ids[row] for hits in all_hits for row, _ in hits}
    chunks = load_chunks(args.split, wanted)

    summary: list[tuple[str, float, int]] = []
    for question, hits in zip(questions, all_hits):
        print(f"\n=== {question}")
        doc_ids: set[Any] = set()
        for rank, (row, score) in enumerate(hits, start=1):
            record = chunks[ids[row]]
            doc_ids.add(record["doc_id"])
            print(
                f"{rank}. score {score:.4f} | doc {record['doc_id']} "
                f"chunk {record['chunk_index']}"
            )
            print(f"   {preview(record['text'])}")
        summary.append((question, hits[0][1], len(doc_ids)))

    print("\nSummary (top-1 score, distinct documents in the top results):")
    for question, top_score, distinct_docs in summary:
        print(f"  {top_score:.4f} | {distinct_docs}/{args.k} docs | {question[:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
