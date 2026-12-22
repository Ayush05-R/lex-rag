import re
from functools import cache

from wordfreq import zipf_frequency

CANDIDATES = ("no", "not", "non")

# Hand-checked answers only.
OVERRIDES = {}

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

# Second word -> first word, for two glued words.
SPLIT_WORDS = {"doubt": "no", "guilty": "not"}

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
    lower_token = token.lower()

    if lower_token in REAL_WORDS or lower_token in AMBIGUOUS:
        return token

    if lower_token in OVERRIDES:
        repaired = OVERRIDES[lower_token]
        return repaired.capitalize() if token[0].isupper() else repaired

    valid_candidates = []
    for candidate in CANDIDATES:
        repaired = lower_token.replace("number", candidate)
        if repaired != lower_token:
            score = zipf_frequency(repaired, "en")
            if score > ZIPF_THRESHOLD:
                valid_candidates.append((score, repaired))

    if valid_candidates:
        repaired = max(valid_candidates, key=lambda item: item[0])[1]
        return repaired.capitalize() if token[0].isupper() else repaired

    second = lower_token.removeprefix("number")
    if second != lower_token and second in SPLIT_WORDS:
        result = f"{SPLIT_WORDS[second]} {second}"
        return result.capitalize() if token[0].isupper() else result

    return token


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
