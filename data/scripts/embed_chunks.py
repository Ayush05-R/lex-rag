"""Embed data/processed/chunks_<split>.jsonl -> embeddings_<split>.npy + ids_<split>.json

Usage:
  uv run python -m data.scripts.embed_chunks train 500     # benchmark only, saves nothing
  uv run python -m data.scripts.embed_chunks train         # full split, saves files
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.core.embeddings import MODEL_NAME

PROC = Path("data/processed")
VALID_SPLITS = ("train", "dev", "test")
EMBED_DIM = 384
# 32 is safe for a 4 GB GPU. encode() sends the longest texts first,
# so an out-of-memory error would show up immediately, not mid-run.
BATCH_SIZE = 32


def parse_args() -> tuple[str, int | None]:
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m data.scripts.embed_chunks <train|dev|test> [limit]")

    split = sys.argv[1]
    if split not in VALID_SPLITS:
        sys.exit(f"Unknown split '{split}'. Choose one of: {', '.join(VALID_SPLITS)}")

    limit = None
    if len(sys.argv) > 2:
        try:
            limit = int(sys.argv[2])
        except ValueError:
            sys.exit(f"limit must be an integer, got '{sys.argv[2]}'")
        if limit <= 0:
            sys.exit("limit must be a positive integer")
    return split, limit


def pick_device(limit: int | None) -> str:
    if torch.cuda.is_available():
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
        return "cuda"
    if limit is None:
        sys.exit(
            "CUDA is not available: refusing to run a full split on CPU (it takes hours). "
            "Fix torch, or pass a limit to run a benchmark."
        )
    print("Using device: cpu (benchmark only)")
    return "cpu"


def load_chunks(split: str, limit: int | None) -> list[dict]:
    path = PROC / f"chunks_{split}.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found. Run build_chunks first.")
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))
    return rows


def check_embeddings(emb: np.ndarray, n_rows: int) -> None:
    if emb.shape != (n_rows, EMBED_DIM):
        sys.exit(f"Bad shape {emb.shape}, expected ({n_rows}, {EMBED_DIM})")
    if np.isnan(emb).any():
        sys.exit("Embeddings contain NaN values, refusing to save")
    norms = np.linalg.norm(emb, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        sys.exit("Embeddings are not unit length, refusing to save")
    print("checks passed: shape, no NaN, unit norms")


def main() -> None:
    split, limit = parse_args()
    device = pick_device(limit)

    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = 512

    rows = load_chunks(split, limit)
    texts = [r["text"] for r in rows]

    if device == "cuda":
        model.encode(texts[:BATCH_SIZE], batch_size=BATCH_SIZE)  # warm-up, not timed

    start = time.time()
    emb = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,  # unit vectors -> cosine = dot product
        show_progress_bar=True,
    )
    elapsed = time.time() - start
    print(f"shape={emb.shape}  {len(texts) / elapsed:.1f} chunks/sec")

    emb = emb.astype(np.float32)
    check_embeddings(emb, len(rows))

    if limit is not None:
        print("benchmark run, nothing saved")
        return

    np.save(PROC / f"embeddings_{split}.npy", emb)
    with open(PROC / f"ids_{split}.json", "w", encoding="utf-8") as f:
        json.dump([r["chunk_id"] for r in rows], f)
    print(f"saved {split}")


if __name__ == "__main__":
    main()
