"""
Step 1: read Base.csv, check it, and save it as Parquet.

    python -m lifecycle.data

Parquet instead of CSV for everything after this step: it keeps the column types and reads much faster.
"""
from pathlib import Path

import pandas as pd

from lifecycle import schema as s

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "Base.csv"
CLEAN = ROOT / "data" / "processed" / "base.parquet"


def check(df: pd.DataFrame) -> None:
    """Stop if this is not the file we expect. A wrong file that loads quietly costs days later."""
    expected = {s.TARGET, s.TIME, *s.FEATURES}
    missing, extra = expected - set(df.columns), set(df.columns) - expected
    if missing or extra:
        raise ValueError(f"wrong columns. missing: {sorted(missing)}, not expected: {sorted(extra)}")
    if not set(df[s.TARGET].unique()) <= {0, 1}:
        raise ValueError("fraud_bool must be 0 or 1")
    if set(df[s.TIME].unique()) != set(range(8)):
        raise ValueError(f"expected months 0-7, found {sorted(df[s.TIME].unique())}")
    for col in s.BINARY:
        if not set(df[col].unique()) <= {0, 1}:
            raise ValueError(f"{col} must be 0 or 1")
    if df.isna().any().any():
        raise ValueError("found empty cells, but this dataset marks unknown values with negative numbers")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Turn hidden missing values into real ones and set the types. No row is dropped, nothing is filled in."""
    df = df.copy()
    for col in s.NEGATIVE_MEANS_MISSING:
        df[col] = df[col].astype("float32").where(df[col] >= 0)
    for col in s.CATEGORICAL:
        df[col] = df[col].astype("category")
    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split by time, never at random: a bank trains on the past and decides about the future. A random
    split would let the model learn from months it is then tested on, and the score would look too good.
    """
    return df[df[s.TIME].isin(s.DEV_MONTHS)], df[df[s.TIME].isin(s.TEST_MONTHS)]


def load() -> pd.DataFrame:
    if not CLEAN.exists():
        raise SystemExit("Prepare the data first: python -m lifecycle.data")
    return pd.read_parquet(CLEAN)


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"Not found: {RAW}\nDownload Base.csv (see README) and put it there.")
    df = pd.read_csv(RAW).rename(columns=s.RENAME)
    check(df)
    n_duplicates = int(df.duplicated().sum())
    df = clean(df)
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN, index=False)
    dev, test = split(df)
    print(f"rows: {len(df):,}   features: {len(s.FEATURES)}   identical rows: {n_duplicates:,}")
    print(f"development months 0-5: {len(dev):,} rows   locked test months 6-7: {len(test):,} rows")
    print(f"saved: {CLEAN} ({CLEAN.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
