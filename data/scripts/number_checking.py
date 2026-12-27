import re
from collections import Counter

import pandas as pd
from wordfreq import zipf_frequency

SPLITS = ["train", "dev", "test"]
PATH_TEMPLATE = "data/processed/{split}_clean.csv"
TOP_N = 30
ZIPF_REAL_WORD = 2.0

STANDALONE_RE = re.compile(r"\bnumber\b", re.IGNORECASE)
CONTEXT_RE = re.compile(r"(\w+)\s+number\s+(\w+)", re.IGNORECASE)
GLUED_RE = re.compile(r"\w*number\w*")


def load_texts(split):
    df = pd.read_csv(PATH_TEMPLATE.format(split=split))
    return df["text"].tolist()


def count_standalone(texts):
    total = 0
    docs_affected = 0
    for text in texts:
        matches = STANDALONE_RE.findall(text)
        total += len(matches)
        if matches:
            docs_affected += 1
    return total, docs_affected


def next_word_table(texts):
    before = Counter()
    after = Counter()
    for text in texts:
        for prev_word, next_word in CONTEXT_RE.findall(text):
            before[prev_word.lower()] += 1
            after[next_word.lower()] += 1
    return before, after


def glued_tokens(texts):
    counts = Counter()
    for text in texts:
        for token in GLUED_RE.findall(text.lower()):
            if token != "number":
                counts[token] += 1
    return counts


def print_counter(title, counter, with_zipf=False):
    print(f"  {title}")
    for word, count in counter.most_common(TOP_N):
        if with_zipf:
            zipf = zipf_frequency(word, "en")
            flag = "real?" if zipf >= ZIPF_REAL_WORD else "SUSPECT"
            print(f"    {word:<25}{count:>8}   zipf={zipf:.2f}  {flag}")
        else:
            print(f"    {word:<25}{count:>8}")


def print_report(split, texts):
    total, docs_affected = count_standalone(texts)
    before, after = next_word_table(texts)
    glued = glued_tokens(texts)

    print("=" * 60)
    print(f"SPLIT: {split}  ({len(texts)} docs)")
    print(f"  standalone 'number': {total}  in {docs_affected} docs")
    print(f"  distinct glued tokens: {len(glued)}  total: {sum(glued.values())}")
    print_counter("top words AFTER 'number':", after)
    print_counter("top words BEFORE 'number':", before)
    print_counter("top glued tokens:", glued, with_zipf=True)


def main():
    for split in SPLITS:
        texts = load_texts(split)
        print_report(split, texts)


if __name__ == "__main__":
    main()
