"""Download, decode, load and fingerprint the South German Credit dataset (UCI 522, 1,000 applicants)."""

import hashlib
import io
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .schema import CODES, COLUMNS, NUMERIC, SOURCE_NAMES, TARGET, TARGET_CODES

SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/522/south+german+credit"
URL = "https://archive.ics.uci.edu/static/public/522/south+german+credit.zip"
ZIP_SHA256 = "0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551"
MEMBER = "SouthGermanCredit.asc"


def fetch(url: str = URL, attempts: int = 3, timeout: float = 30) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except OSError:  # no connection, a timeout or an HTTP error
            if attempt == attempts:
                raise
            time.sleep(2**attempt)


def decode(raw: pd.DataFrame) -> pd.DataFrame:
    """Codes to labels, German to English names. An unknown code stops here, before it can become a gap."""
    if missing := set(SOURCE_NAMES.values()) - set(raw):
        raise ValueError(f"the source file has no column {sorted(missing)}")
    df = pd.DataFrame({c: raw[SOURCE_NAMES[c]] for c in [*COLUMNS, TARGET]})
    for column, labels in (CODES | {TARGET: TARGET_CODES}).items():
        if unknown := set(df[column]) - set(labels):
            raise ValueError(f"{column} has codes that are not in the code table: {sorted(unknown)}")
        df[column] = df[column].map(labels)
    return df


def download(path: str | Path = "data/credit.csv", sha256: str = ZIP_SHA256) -> Path:
    archive = fetch()
    if (got := hashlib.sha256(archive).hexdigest()) != sha256:
        raise ValueError(f"the file at {URL} changed: expected sha256 {sha256}, got {got}")
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        raw = pd.read_csv(io.BytesIO(files.read(MEMBER)), sep=" ")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    decode(raw).to_csv(out, index=False)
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
