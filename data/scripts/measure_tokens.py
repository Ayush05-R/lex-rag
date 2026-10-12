import pandas as pd
from transformers import AutoTokenizer

CSV_PATH = "data/processed/dev_clean.csv"
SAMPLE_SIZE = 200

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

df = pd.read_csv(CSV_PATH)
sample = df["text"].sample(n=SAMPLE_SIZE, random_state=42)

ratios = []
for text in sample:
    n_words = len(text.split())
    n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    ratios.append(n_tokens / n_words)
    
ratios = pd.Series(ratios)
print(f"Mean token per word: {ratios.mean(): .3f}")
print(f"Min: {ratios.min(): .3f}, Max: {ratios.max(): .3f}")
print(f"Std dev: {ratios.std(): .3f}")