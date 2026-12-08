import pandas as pd
from transformers import AutoTokenizer

from app.core.sentence_splitter import split_sentences

df = pd.read_csv("data/processed/train_clean.csv")
sample = df["text"].sample(n=200, random_state=42)

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

for text in sample:
    for sentence in split_sentences(text):
        n = len(tokenizer.encode(sentence, add_special_tokens=False))
        if n > 400:
            print(n, "|", sentence[:300])
            print()
