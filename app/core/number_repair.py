import re
from functools import cache

from wordfreq import zipf_frequency

CANDIDATES = tuple("no" + extra for extra in ("", "m", "n", "r", "t", "u", "v", "w"))

# Hand-checked answers only.
OVERRIDES = {"numberone": "no one", "numberguilty": "not guilty"}

STRONG_ZIPF = 3.0  # a clearly real single word
SPLIT_ZIPF = 3.5  # second half must be a common word

# Two or more real words fit, so leave these unchanged.
AMBIGUOUS = {"numbere"}

REAL_WORDS = {
    "number",
    "numbers",
    "numbered",
    "numbering",
    "renumber",
    "renumbers",
    "renumbered",
    "renumbering",
}

AUX_VERBS = {
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "am",
    "do",
    "does",
    "did",
    "has",
    "have",
    "had",
    "can",
    "could",
    "will",
    "would",
    "shall",
    "should",
    "may",
    "might",
    "must",
}

ZIPF_THRESHOLD = 2.5
TOKEN_PATTERN = re.compile(r"[A-Za-z]*number[A-Za-z]*", re.IGNORECASE)
PREV_WORD = re.compile(r"([A-Za-z]+)\s+$")
NEXT_WORD = re.compile(r"\s*(\w+)")


@cache
def decode_token(token: str) -> str:
    """Repair a number-corrupted token."""
    lower = token.lower()

    if lower in REAL_WORDS or lower in AMBIGUOUS:
        return token

    repaired = OVERRIDES.get(lower)

    if repaired is None:
        options = [lower.replace("number", c) for c in CANDIDATES]
        best = max(options, key=lambda word: zipf_frequency(word, "en"))
        score = zipf_frequency(best, "en")
        rest = lower.removeprefix("number")

        if score >= STRONG_ZIPF:
            repaired = best
        elif (
            rest != lower
            and len(rest) >= 4
            and zipf_frequency(rest, "en") >= SPLIT_ZIPF
        ):
            repaired = f"no {rest}"
        elif score > ZIPF_THRESHOLD:
            repaired = best
        else:
            return token

    return repaired.capitalize() if token[0].isupper() else repaired


def decide_standalone(prev_word: str, next_word: str) -> str:
    """Choose between 'not' and 'number' for a standalone 'number'."""
    if next_word[:1].isdigit():
        return "number"
    if prev_word.lower() in AUX_VERBS:
        return "not"
    return "number"


def repair_text(text: str) -> str:
    """Repair every number-corrupted token in a text."""

    def replace(match: re.Match) -> str:
        token = match.group()
        if token.lower() != "number":
            return decode_token(token)

        before = PREV_WORD.search(text[max(0, match.start() - 30) : match.start()])
        after = NEXT_WORD.match(text, match.end())
        choice = decide_standalone(
            before.group(1) if before else "",
            after.group(1) if after else "",
        )
        if choice == "number":
            return token
        return choice.capitalize() if token[0].isupper() else choice

    return TOKEN_PATTERN.sub(replace, text)
