import re

ABBREVIATIONS = {"v", "mr", "dr", "ex", "no", "nos", "co", "smt", "u.p", "o.s"}

CANDIDATE = re.compile(r"(\S+)\. +(?=[A-Z])")


def is_fake_ending(word: str) -> bool:
    w = word.strip("()[]\"',;:").lower()
    if w in ABBREVIATIONS:
        return True
    if len(w) == 1 and w.isalpha():
        return True
    if w.isdigit() and len(w) <= 2:
        return True
    return bool(w.isdigit() and len(w) <= 2)


def split_sentences(text: str) -> list[str]:
    sentences = []
    start = 0
    for match in CANDIDATE.finditer(text):
        word = match.group(1)
        if is_fake_ending(word):
            continue
        end = match.end()
        sentences.append(text[start:end].strip())
        start = end
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences
