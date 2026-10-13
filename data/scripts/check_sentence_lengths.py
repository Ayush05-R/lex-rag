import pandas as pd
from transformers import AutoTokenizer

from app.core.sentence_splitter import split_sentences

df = pd.read_csv("data/processed/train_clean.csv")
sample = df["text"].sample(n=200, random_state=42)

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

lengths = []
for text in sample:
    for sentence in split_sentences(text):
        lengths.append(len(tokenizer.encode(sentence, add_special_tokens=False)))

lengths = pd.Series(lengths)
print("Total sentences:", len(lengths))
print(lengths.describe())
print("Sentences over 400 tokens:", (lengths > 400).sum())
print("Sentences over 510 tokens:", (lengths > 510).sum())
