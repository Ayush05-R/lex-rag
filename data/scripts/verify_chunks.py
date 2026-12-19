import pandas as pd
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

for split in ["train", "dev", "test"]:
    docs = pd.read_csv(f"data/processed/{split}_clean.csv")
    chunks = pd.read_json(
        f"data/processed/chunks_{split}.jsonl",
        lines=True,
        dtype={"doc_id": str, "chunk_id": str},
    )

    print("==", split, "==")
    print("Chunks:", len(chunks))
    print("Docs with no chunks:", len(set(docs["id"]) - set(chunks["doc_id"])))
    print("Duplicate chunk_ids:", chunks["chunk_id"].duplicated().sum())
    print("Empty chunks:", (chunks["text"].str.strip() == "").sum())
    print("Chunks over 510 (stored count):", (chunks["token_count"] > 510).sum())
    print("Chunks under 100 tokens:", (chunks["token_count"] < 100).sum())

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
