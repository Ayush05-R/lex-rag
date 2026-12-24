import sys

import pandas as pd
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

any_problem = False
for split in ["train", "dev", "test"]:
    docs = pd.read_csv(f"data/processed/{split}_clean.csv")
    chunks = pd.read_json(
        f"data/processed/chunks_{split}.jsonl",
        lines=True,
        dtype={"doc_id": str, "chunk_id": str},
    )

    print("==", split, "==")

    total_chunks = len(chunks)
    print("Chunks:", total_chunks)

    docs_no_chunks = len(set(docs["id"]) - set(chunks["doc_id"]))
    print("Docs with no chunks:", docs_no_chunks)

    duplicate_chunks = chunks["chunk_id"].duplicated().sum()
    print("Duplicate chunk_ids:", duplicate_chunks)

    empty_chunks = (chunks["text"].str.strip() == "").sum()
    print("Empty chunks:", empty_chunks)

    chunks_over_510 = (chunks["token_count"] > 510).sum()
    print("Chunks over 510 (stored count):", chunks_over_510)

    chunks_under_100 = (chunks["token_count"] < 100).sum()
    print("Chunks under 100 tokens:", chunks_under_100)

    bad_order = 0
    for _, group in chunks.groupby("doc_id"):
        if list(group["chunk_index"]) != list(range(len(group))):
            bad_order += 1
    print("Docs with out-of-order chunk_index:", bad_order)

    sample = chunks.sample(n=2000, random_state=42)
    wrong = 0
    for text, stored in zip(sample["text"], sample["token_count"]):
        if len(tokenizer.encode(text, add_special_tokens=False)) != stored:
            wrong += 1
    print("Stored counts wrong in sample of 2000:", wrong)
    print()

    if any(
        [
            docs_no_chunks,
            duplicate_chunks,
            empty_chunks,
            chunks_over_510,
            bad_order,
            wrong,
        ]
    ):
        any_problem = True

if any_problem:
    sys.exit(1)
