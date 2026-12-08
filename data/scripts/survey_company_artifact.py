import re
from collections import Counter

import pandas as pd

df = pd.read_csv("data/processed/train_clean.csv")

pattern = re.compile(r"\bcompany[a-z]+")
counter = Counter()
docs_hit = 0

for text in df["text"]:
    found = pattern.findall(text)
    if found:
        docs_hit += 1
        counter.update(found)

print("Docs containing a company-prefixed word:", docs_hit, "out of", len(df))
print("Total matches:", sum(counter.values()))
print("Top 40:")
for word, n in counter.most_common(40):
    print(f"{n:>6}  {word}")
