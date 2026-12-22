"""Read-only decode check for the "number" corruption.

Hypothesis: the three characters "no?" were replaced by "number"
(notice -> numberice, cannot -> cannumber). This script:
  1. counts the damage and prints a coverage table (like company_checking.py),
  2. guesses the original word for the most frequent damaged tokens,
  3. samples standalone "number" to see how often it is NOT "not".
Nothing is written to disk.

Usage:
  uv run python -m data.scripts.number_decode_check
"""

import random
import re
import string
from collections import Counter
from functools import cache
from pathlib import Path

import pandas as pd
from wordfreq import zipf_frequency

SPLITS = ("train", "dev", "test")
DATA_DIR = Path("data/processed")

WORD_RE = re.compile(r"[A-Za-z]+")
# Real words containing "number". "numbered" is deliberately NOT here:
# it is probably "noted" damaged, so it must go through the decoder.
LEGIT = {
    "numbers",
    "numbering",
    "numberings",
    "numberless",
    "outnumber",
    "outnumbers",
    "outnumbered",
    "renumber",
    "renumbered",
    "renumbering",
    "unnumbered",
}
# Words that, right before a standalone "number", mean it is almost surely "not".
AUX = {
    "is", "was", "does", "did", "could", "do", "are", "would", "were",
    "has", "had", "should", "shall", "may", "will", "have", "need", "must",
    "might", "can", "am", "be", "been", "being",
}  # fmt: skip
PUNCT = ".,;:!?()[]\"'"

COVERAGE_POINTS = (50, 100, 200, 500, 1000)
TOP_DECODE = 60
TOP_INSIDE = 30
SAMPLE_COUNT = 25
CONTEXT_WORDS = 5
TIE_GAP = 0.3  # best vs second-best zipf closer than this -> AMBIG
MIN_ZIPF = 1.0  # best guess below this -> NONE (no real word found)
MIN_RIGHT_LEN = 3  # the "no <word>" guess needs a real word of 3+ letters
SEED = 0


def load_texts(split: str) -> list[str]:
    df = pd.read_csv(DATA_DIR / f"{split}_clean.csv", usecols=["text"])
    return df["text"].tolist()


def classify_words(
    texts: list[str],
) -> tuple[int, int, Counter, Counter]:
    standalone = 0
    legit = 0
    start_counter: Counter = Counter()  # damage at word start: numberice
    inside_counter: Counter = Counter()  # damage mid-word: cannumber
    for text in texts:
        for word in WORD_RE.findall(text.lower()):
            if "number" not in word:
                continue
            if word == "number":
                standalone += 1
            elif word in LEGIT:
                legit += 1
            elif word.startswith("number"):
                start_counter[word] += 1
            else:
                inside_counter[word] += 1
    return standalone, legit, start_counter, inside_counter


@cache
def decode_candidates(token: str) -> list[tuple[float, str]]:
    """Return the two best guesses (zipf score, word) for one damaged token."""
    i = token.find("number")
    before = token[:i]
    after = token[i + len("number") :]

    scored = []
    for letter in string.ascii_lowercase:
        candidate = before + "no" + letter + after
        scored.append((zipf_frequency(candidate, "en"), candidate))

    # The eaten third character may have been a space: "numberdoubt" = "no doubt".
    if not before and len(after) >= MIN_RIGHT_LEN:
        score = min(zipf_frequency("no", "en"), zipf_frequency(after, "en"))
        scored.append((score, "no " + after))

    scored.sort(reverse=True)
    return scored[:2]


def print_coverage(glued: Counter, glued_total: int) -> None:
    print("\nCoverage: how much of the damage the top-N distinct tokens explain")
    running = 0
    for rank, (_, count) in enumerate(glued.most_common(), start=1):
        running += count
        if rank in COVERAGE_POINTS:
            print(f"  top {rank:>4}: {running / glued_total:6.2%}")


def print_decode_table(title: str, counter: Counter, n: int) -> None:
    print(f"\n{title}")
    for token, count in counter.most_common(n):
        (best_z, best), (second_z, second) = decode_candidates(token)
        as_is = zipf_frequency(token, "en")
        if best_z < MIN_ZIPF:
            flag = "NONE"
        elif best_z - second_z < TIE_GAP:
            flag = "AMBIG"
        else:
            flag = ""
        print(
            f"  {token:<22}{count:>8,}  -> {best:<18}{best_z:5.2f}"
            f"  | 2nd {second:<16}{second_z:5.2f}"
            f"  | as-is {as_is:4.2f}  {flag}"
        )


def standalone_contexts(texts: list[str]) -> tuple[Counter, list[str]]:
    buckets: Counter = Counter()
    other_samples: list[str] = []
    for text in texts:
        tokens = text.split()
        for i, token in enumerate(tokens):
            if token.lower().strip(PUNCT) != "number":
                continue
            prev_word = tokens[i - 1].lower().strip(PUNCT) if i > 0 else ""
            next_word = tokens[i + 1] if i + 1 < len(tokens) else ""

            if next_word[:1].isdigit():
                bucket = "digit_next"  # probably "no. 1"
            elif prev_word in AUX:
                bucket = "aux_before"  # probably "not"
            else:
                bucket = "other"
            buckets[bucket] += 1

            if bucket == "other":
                low = max(0, i - CONTEXT_WORDS)
                high = i + CONTEXT_WORDS + 1
                other_samples.append(" ".join(tokens[low:high]))
    return buckets, other_samples


def report_split(split: str) -> None:
    texts = load_texts(split)
    standalone, legit, start_counter, inside_counter = classify_words(texts)
    glued = start_counter + inside_counter
    glued_total = sum(glued.values())

    print("=" * 78)
    print(f"SPLIT: {split}  ({len(texts):,} docs)")
    print(f"standalone 'number':   {standalone:,}")
    print(f"legit-list words:      {legit:,}")
    print(f"glued (damaged) total: {glued_total:,}")
    print(
        f"  START of word:       {sum(start_counter.values()):,}"
        f"  ({len(start_counter):,} distinct)"
    )
    print(
        f"  INSIDE a word:       {sum(inside_counter.values()):,}"
        f"  ({len(inside_counter):,} distinct)"
    )

    if glued_total:
        print_coverage(glued, glued_total)
        print_decode_table(
            f"Top {TOP_DECODE} damaged tokens, decoded:", glued, TOP_DECODE
        )
        print_decode_table(
            f"Top {TOP_INSIDE} INSIDE-word cases, decoded:", inside_counter, TOP_INSIDE
        )

    buckets, other_samples = standalone_contexts(texts)
    print("\nStandalone 'number' by context:")
    for name in ("digit_next", "aux_before", "other"):
        share = buckets[name] / standalone if standalone else 0.0
        print(f"  {name:<12}{buckets[name]:>9,}  ({share:6.2%})")

    rng = random.Random(SEED)
    picked = rng.sample(other_samples, min(SAMPLE_COUNT, len(other_samples)))
    print(f"\n{len(picked)} random samples from the 'other' bucket:")
    for sample in picked:
        print(f"  ... {sample} ...")


def main() -> None:
    for split in SPLITS:
        report_split(split)


if __name__ == "__main__":
    main()
