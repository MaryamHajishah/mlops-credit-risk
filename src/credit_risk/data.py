"""Download, load and fingerprint the German Credit dataset (OpenML credit-g, 1,000 applicants)."""

import hashlib
from pathlib import Path

import pandas as pd

from .schema import COLUMNS, NUMERIC, TARGET


def download(path: str | Path = "data/credit.csv") -> Path:
    from sklearn.datasets import fetch_openml

    frame = fetch_openml("credit-g", version=1, as_frame=True, parser="auto").frame
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    return out


def load(path: str | Path) -> pd.DataFrame:
    """Read the CSV without hiding problems: an empty cell stays missing so validation can see it."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for col in NUMERIC:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 of the parsed values, so formatting differences in the CSV do not matter."""
    columns = [c for c in [*COLUMNS, TARGET] if c in df]
    canonical = df[columns].to_csv(index=False, float_format="%.10g", lineterminator="\n")
    return hashlib.sha256(canonical.encode()).hexdigest()


if __name__ == "__main__":
    saved = download()
    print(f"Saved {saved}, sha256 {fingerprint(load(saved))}")
