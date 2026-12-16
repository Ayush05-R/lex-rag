import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

from app.core.text_repair import build_vocab, repair_text

PROC = Path("data/processed")
BACKUP = PROC / "backup"
SPLITS = ("train", "dev", "test")
TOP_N = 40


def source_path(split: str) -> Path:
    saved = BACKUP / f"{split}_clean.csv"
    if not saved.exists():
        BACKUP.mkdir(exist_ok=True)
        shutil.copy(PROC / f"{split}_clean.csv", saved)
    return saved


def main() -> None:
    vocab = build_vocab(pd.read_csv(source_path("train"), usecols=["text"])["text"])
    print(f"corpus vocab size: {len(vocab):,}")

    for split in SPLITS:
        df = pd.read_csv(source_path(split))
        log: list = []
        df["text"] = [repair_text(t, vocab, log) for t in df["text"]]

        status = Counter(s for s, _, _ in log)
        print(f"\n== {split} ==")
        for name in ("fixed", "ambiguous", "unresolved"):
            print(f"  {name:<11}{status[name]:>10,}")

        if split == "train":
            unresolved = Counter(w for s, w, _ in log if s == "unresolved")
            ambiguous = Counter(
                (w.lower(), r.lower()) for s, w, r in log if s == "ambiguous"
            )
            print(f"  top {TOP_N} unresolved:")
            for word, n in unresolved.most_common(TOP_N):
                print(f"    {word:<28}{n:>8,}")
            print(f"  top {TOP_N} ambiguous (damaged -> chosen):")
            for (word, chosen), n in ambiguous.most_common(TOP_N):
                print(f"    {word:<24}-> {chosen:<20}{n:>8,}")

        df.to_csv(PROC / f"{split}_clean.csv", index=False)


if __name__ == "__main__":
    main()
