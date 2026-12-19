import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

SOURCE = Path("data/processed/backup/train_clean.csv")
WORD_RE = re.compile(r"[A-Za-z]+")
TOP = 8


def main() -> None:
    forms = {f.lower() for f in sys.argv[1:]}
    surface = {f: Counter() for f in forms}
    before = {f: Counter() for f in forms}
    after = {f: Counter() for f in forms}

    for text in pd.read_csv(SOURCE, usecols=["text"])["text"]:
        words = WORD_RE.findall(text)
        for i, word in enumerate(words):
            key = word.lower()
            if key not in forms:
                continue
            surface[key][word] += 1
            if i > 0:
                before[key][words[i - 1]] += 1
            if i + 1 < len(words):
                after[key][words[i + 1]] += 1

    for form in sorted(forms):
        print(f"\n== {form} ==")
        print("  forms: ", surface[form].most_common(TOP))
        print("  before:", before[form].most_common(TOP))
        print("  after: ", after[form].most_common(TOP))


if __name__ == "__main__":
    main()
