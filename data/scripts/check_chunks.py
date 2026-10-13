import pandas as pd
from transformers import AutoTokenizer

from app.core.chunker import chunk_sentences
from app.core.sentence_splitter import split_sentences

df = pd.read_csv("data/processed/train_clean.csv")
sample = df["text"].sample(n=200, random_state=42)

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")


def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False))


chunk_counts = []
chunk_sizes = []
for text in sample:
    chunks = chunk_sentences(split_sentences(text), count_tokens)
    chunk_counts.append(len(chunks))
    for chunk in chunks:
        chunk_sizes.append(count_tokens(chunk))

chunk_counts = pd.Series(chunk_counts)
chunk_sizes = pd.Series(chunk_sizes)

print("Chunks per doc:")
print(chunk_counts.describe())
print()
print("Chunk size in tokens:")
print(chunk_sizes.describe())
print()
print("Chunks over 510 tokens:", (chunk_sizes > 510).sum())
