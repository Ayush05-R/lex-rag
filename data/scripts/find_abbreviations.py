import re
from collections import Counter

import pandas as pd

df = pd.read_csv("data/processed/train_clean.csv")
sample = df["text"].sample(n=500, random_state=42)

pattern = re.compile(r"(\S+)\. [A-Z]")
counter = Counter()

for text in sample:
    counter.update(pattern.findall(text))

for word, n in counter.most_common(100):
    print(f"{n:>6}  {word}.")
