"""Verify embeddings_<split>.npy against ids_<split>.json and chunks_<split>.jsonl."""

import json
import sys
from pathlib import Path

import numpy as np

SPLITS = ["train", "dev", "test"]
EXPECTED_DIM = 384
NORM_TOLERANCE = 1e-3
CHUNKS_DIR = Path("data/processed")  # chunks_<split>.jsonl
EMB_DIR = Path("data/processed")  # CHECK embed_chunks.py for the real folder


def load_split(split: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Return (embeddings, ids_from_ids_file, chunk_ids_from_jsonl)."""
    embeddings = np.load(EMB_DIR / f"embeddings_{split}.npy")

    with open(EMB_DIR / f"ids_{split}.json", encoding="utf-8") as f:
        ids = json.load(f)

    chunk_ids = []
    with open(CHUNKS_DIR / f"chunks_{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunk_ids.append(json.loads(line)["chunk_id"])

    return embeddings, ids, chunk_ids


def check_split(
    embeddings: np.ndarray, ids: list[str], chunk_ids: list[str]
) -> list[str]:
    """Return a list of problem messages. Empty list = clean."""
    problems = []

    # Check 1 - row counts. If this fails, the other checks are meaningless.
    n_emb, n_ids, n_chunks = embeddings.shape[0], len(ids), len(chunk_ids)
    if not (n_emb == n_ids == n_chunks):
        problems.append(
            f"row count mismatch: embeddings={n_emb}, ids={n_ids}, chunks={n_chunks}"
        )
        return problems

    # Check 2 - dimension (guard against a wrong or 1-D array).
    if embeddings.ndim != 2 or embeddings.shape[1] != EXPECTED_DIM:
        problems.append(f"bad shape {embeddings.shape}, expected (N, {EXPECTED_DIM})")
        return problems

    # Check 3 - order: report WHERE the first mismatch is.
    if ids != chunk_ids:
        for i, (a, b) in enumerate(zip(ids, chunk_ids)):
            if a != b:
                problems.append(
                    f"order mismatch at row {i}: ids file has {a!r}, chunks file has {b!r}"
                )
                break

    # Check 4 - duplicate ids.
    n_dupes = len(ids) - len(set(ids))
    if n_dupes:
        problems.append(f"{n_dupes} duplicate ids")

    # Check 5 - NaN / Inf.
    n_bad_rows = (~np.isfinite(embeddings).all(axis=1)).sum()
    if n_bad_rows:
        problems.append(f"{n_bad_rows} rows contain NaN or Inf")
        return problems  # norms would be garbage

    # Check 6 - norms: zero vectors and non-unit rows are different problems.
    norms = np.linalg.norm(embeddings, axis=1)
    n_zero = (norms < 1e-6).sum()
    if n_zero:
        problems.append(f"{n_zero} zero vectors (never embedded)")
    n_not_unit = (~np.isclose(norms, 1.0, atol=NORM_TOLERANCE)).sum() - n_zero
    if n_not_unit:
        problems.append(
            f"{n_not_unit} rows not unit length "
            f"(norm range {norms.min():.4f} to {norms.max():.4f})"
        )

    return problems


def main() -> None:
    any_problems = False

    for split in SPLITS:
        embeddings, ids, chunk_ids = load_split(split)
        problems = check_split(embeddings, ids, chunk_ids)

        print(
            f"{split}: {embeddings.shape[0]} vectors x "
            f"{embeddings.shape[1] if embeddings.ndim == 2 else '?'}, "
            f"{len(problems)} problems"
        )
        for p in problems:
            print(f"  - {p}")

        if problems:
            any_problems = True

    if any_problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
