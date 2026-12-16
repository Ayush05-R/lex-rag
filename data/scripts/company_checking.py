"""Inventory every word containing 'company' in train_clean.csv.

Usage:
  uv run python -m data.scripts.inventory_company
"""

import re
from collections import Counter
from pathlib import Path

import pandas as pd

TRAIN_PATH = Path("data/processed/train_clean.csv")

# Real English words that legitimately contain "company".
LEGIT = {
    "company",
    "companies",
    "accompany",
    "accompanied",
    "accompanying",
    "accompanies",
    "accompaniment",
}
WORD_RE = re.compile(r"[A-Za-z]+")
COVERAGE_POINTS = (50, 100, 200, 500, 1000)


def main() -> None:
    df = pd.read_csv(TRAIN_PATH, usecols=["text"])

    start_counter: Counter = Counter()  # damage at the start: companyrt
    inside_counter: Counter = Counter()  # damage mid-word: reconstruct-style
    legit_total = 0

    for text in df["text"]:
        for word in WORD_RE.findall(text.lower()):
            if "company" not in word:
                continue
            if word in LEGIT:
                legit_total += 1
            elif word.startswith("company"):
                start_counter[word] += 1
            else:
                inside_counter[word] += 1

    glued = start_counter + inside_counter
    glued_total = sum(glued.values())

    print(f"legit uses:            {legit_total:,}")
    print(f"glued (damaged) total: {glued_total:,}")
    print(
        f"  START of word:       {sum(start_counter.values()):,}"
        f"  ({len(start_counter):,} distinct words)"
    )
    print(
        f"  INSIDE a word:       {sum(inside_counter.values()):,}"
        f"  ({len(inside_counter):,} distinct words)"
    )
    print(f"distinct damaged words overall: {len(glued):,}")

    print("\nCoverage: how much of the damage the top-N distinct words explain")
    ranked = glued.most_common()
    running = 0
    for rank, (_, count) in enumerate(ranked, start=1):
        running += count
        if rank in COVERAGE_POINTS:
            print(f"  top {rank:>4}: {running / glued_total:6.2%}")

    print("\nTop 80 damaged words:")
    for word, count in glued.most_common(80):
        print(f"  {word:<28}{count:>8,}")

    print("\nTop 30 INSIDE-word cases:")
    for word, count in inside_counter.most_common(30):
        print(f"  {word:<28}{count:>8,}")


if __name__ == "__main__":
    main()
