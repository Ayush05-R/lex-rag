import shutil
from pathlib import Path

import pandas as pd

from app.core.number_repair import repair_text

PROCESSED = Path("data/processed")
BACKUP = PROCESSED / "backup_company"
SPLITS = ("train", "dev", "test")


def main() -> None:
    BACKUP.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        target = PROCESSED / f"{split}_clean.csv"
        source = BACKUP / target.name

        if not source.exists():
            shutil.copy2(target, source)

        df = pd.read_csv(source)
        repaired = df["text"].map(repair_text)
        changed = int((repaired != df["text"]).sum())
        df["text"] = repaired
        df.to_csv(target, index=False)

        print(f"{split}: {changed} of {len(df)} docs changed")


if __name__ == "__main__":
    main()
