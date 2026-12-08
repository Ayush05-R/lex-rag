import pandas as pd

CSV_PATH = "data/processed/train_clean.csv"

df = pd.read_csv(CSV_PATH)
sample = df["text"].sample(n=200, random_state=42)

single_nl = sample.apply(lambda t: t.count("\n"))
double_nl = sample.apply(lambda t: t.count("\n\n"))

print("Single newline count per doc:")
print(single_nl.describe())
print()
print("Double newline count per doc:")
print(double_nl.describe())
print()
print("Docs with zero newlines:", (single_nl == 0).sum(), "out of", len(sample))

print("\n---- first 1500 chars of one doc (repr) ----")
print(repr(sample.iloc[0][:1500]))
