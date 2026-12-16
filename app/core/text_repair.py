import re
from collections import Counter
from functools import lru_cache

from wordfreq import zipf_frequency

WORD_RE = re.compile(r"[A-Za-z]+")
LEGIT = {
    "company",
    "companies",
    "companys",
    "accompany",
    "accompanied",
    "accompanying",
    "accompanies",
    "accompaniment",
}
PREFIXES = tuple("co" + c for c in "abcdefghijklmnopqrstuvwxyz")
OVERRIDES = {
    "companyl": "coal",
    "companyn": "coin",
    "companyfers": "confers",
    "companyarcener": "coparcener",
    "companyarceners": "coparceners",
    "companyarcenary": "coparcenary",
    "companyarcenery": "coparcenery",
    "companyparcener": "coparcener",
    "companyparceners": "coparceners",
    "companyparcenary": "coparcenary",
    "companyartner": "copartner",
    "companyourable": "colourable",
    "companytemner": "contemner",
    "companytemners": "contemners",
    "companytemnor": "contemnor",
    "companydemner": "condemner",
    "companypendiously": "compendiously",
    "companypendious": "compendious",
    "companynterfoils": "counterfoils",
    "companyntersignatures": "countersignatures",
    "companyntersigning": "countersigning",
    "companynteraffidavit": "counteraffidavit",
    "companytroverting": "controverting",
    "companytroverts": "controverts",
    "companypellable": "compellable",
    "companynisable": "cognisable",
    "companyrciveness": "coerciveness",
    "companyrtmartial": "court-martial",
    "companymercium": "commercium",
    "companyccused": "co-accused",
}
STRONG_ZIPF = 3.0
WEAK_ZIPF = 1.0
HYPHEN_MIN_LEN = 4
HYPHEN_MIN_ZIPF = 3.0
CORPUS_MIN_COUNT = 5


def build_vocab(texts) -> frozenset[str]:
    counts: Counter = Counter()
    for text in texts:
        for word in WORD_RE.findall(text.lower()):
            if "company" not in word:
                counts[word] += 1
    return frozenset(w for w, c in counts.items() if c >= CORPUS_MIN_COUNT)


def _tier(candidate: str, vocab: frozenset[str]) -> tuple[int, float]:
    zipf = zipf_frequency(candidate, "en")
    if zipf >= STRONG_ZIPF:
        return 2, zipf
    if zipf >= WEAK_ZIPF or candidate in vocab:
        return 1, zipf
    return 0, 0.0


@lru_cache(maxsize=None)
def _resolve(rest: str, vocab: frozenset[str]) -> tuple[str, str] | None:
    scored = []
    for prefix in PREFIXES:
        candidate = prefix + rest
        tier, zipf = _tier(candidate, vocab)
        if tier:
            scored.append((tier, zipf, candidate))
    if scored:
        scored.sort(reverse=True)
        top_tier = scored[0][0]
        tied = sum(1 for s in scored if s[0] == top_tier)
        return scored[0][2], ("ambiguous" if tied > 1 else "fixed")
    if len(rest) >= HYPHEN_MIN_LEN and zipf_frequency(rest, "en") >= HYPHEN_MIN_ZIPF:
        return "co-" + rest, "fixed"
    return None


def _match_case(original: str, repaired: str) -> str:
    if original.isupper():
        return repaired.upper()
    if original[0].isupper():
        return repaired.capitalize()
    return repaired


def repair_word(word: str, vocab: frozenset[str]) -> tuple[str, str]:
    low = word.lower()
    if "company" not in low or low in LEGIT:
        return word, "ok"
    if not low.startswith("company"):
        return word, "unresolved"
    if low in OVERRIDES:
        return _match_case(word, OVERRIDES[low]), "fixed"

    resolved = _resolve(low[len("company") :], vocab)
    if resolved is None:
        return word, "unresolved"
    repaired, status = resolved
    return _match_case(word, repaired), status


def repair_text(text: str, vocab: frozenset[str], log: list | None = None) -> str:
    def replace(match: re.Match) -> str:
        original = match.group()
        repaired, status = repair_word(original, vocab)
        if log is not None and status != "ok":
            log.append((status, original, repaired))
        return repaired

    return WORD_RE.sub(replace, text)
