"""Random stand-in data with the right columns. Nothing in it comes from the real dataset."""
import numpy as np
import pandas as pd
import pytest

from lifecycle import schema as s


@pytest.fixture
def raw() -> pd.DataFrame:
    rng, n = np.random.default_rng(0), 8000
    df = pd.DataFrame({c: rng.integers(0, 50, n).astype(float) for c in s.NUMERIC})
    for c in s.BINARY:
        df[c] = rng.integers(0, 2, n)
    for c in s.CATEGORICAL:
        df[c] = rng.choice(["AA", "AB", "AC"], n)
    df[s.TIME] = np.arange(n) % 8
    df[s.TARGET] = (rng.random(n) < 0.05).astype(int)
    for c in s.NEGATIVE_MEANS_MISSING:
        df.loc[rng.random(n) < 0.2, c] = -1
    df["device_fraud_count"] = 0
    return df
