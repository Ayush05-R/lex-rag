import json

import pandas as pd
from transformers import AutoTokenizer

from app.core.chunker import chunk_sentences
from app.core.sentence_splitter import split_sentences

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")


def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False))


for split in ["train", "dev", "test"]:
    df = pd.read_csv(f"data/processed/{split}_clean.csv")
    out_path = f"data/processed/chunks_{split}.jsonl"
    total = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for n, (doc_id, text) in enumerate(zip(df["id"], df["text"]), start=1):
            chunks = chunk_sentences(split_sentences(text), count_tokens)
            for i, chunk in enumerate(chunks):
                record = {
                    "chunk_id": f"{doc_id}_c{i:03d}",
                    "doc_id": doc_id,
                    "chunk_index": i,
                    "text": chunk,
                    "token_count": count_tokens(chunk),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1
            if n % 500 == 0:
                print(split, n, "docs done")
    print(split, "finished:", total, "chunks ->", out_path)
