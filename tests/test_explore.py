import numpy as np
import pandas as pd
import pytest

from lifecycle import schema as s
from lifecycle.data import clean, split
from lifecycle.explore import by_month, drift, missing, psi, single_feature_auc


@pytest.fixture
def dev(raw):
    return split(clean(raw))[0]


def test_psi_is_zero_for_the_same_values_and_grows_with_the_shift():
    x = pd.Series(np.random.default_rng(1).normal(size=20_000))
    assert psi(x, x) == pytest.approx(0)
    assert psi(x, x + 0.2) < psi(x, x + 1)
    assert psi(x, x + 1) > 0.25


def test_psi_notices_more_unknown_values():
    x = pd.Series(np.random.default_rng(1).normal(size=20_000))
    assert psi(x, x.where(np.arange(len(x)) % 2 == 0)) > 0.25


def test_psi_by_hand_for_categories():
    before = pd.Series(["a"] * 50 + ["b"] * 50, dtype="category")
    after = pd.Series(["a"] * 80 + ["b"] * 20, dtype="category")
    assert psi(before, after) == pytest.approx(0.3 * np.log(0.8 / 0.5) - 0.3 * np.log(0.2 / 0.5))


def test_a_column_that_knows_the_answer_stands_out(dev):
    dev = dev.assign(income=1 - dev[s.TARGET])  # lower = more fraud: must be flipped to 1.0
    top = single_feature_auc(dev).iloc[0]
    assert (top.column, top.auc, top.direction) == ("income", 1.0, "lower = more fraud")


def test_constant_column_is_reported(dev):
    t = single_feature_auc(dev).set_index("column")
    assert t.loc["device_fraud_count", "direction"] == "constant"


def test_tables_have_the_expected_shape(dev):
    assert list(by_month(dev)[s.TIME]) == list(s.DEV_MONTHS)
    assert len(missing(dev)) == len(s.NEGATIVE_MEANS_MISSING)
    assert len(drift(dev)) == 30
