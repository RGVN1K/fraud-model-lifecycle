import numpy as np
import pytest

from lifecycle import schema as s
from lifecycle.boosting import (CALENDAR, CHECK_MONTH, MODEL_COLUMNS, TUNE_MONTHS, calibration_error, fit, predict,
                                reliability)
from lifecycle.data import clean, split

SMALL = {"n_estimators": 20, "num_leaves": 4, "min_child_samples": 20}


def test_model_reads_gaps_and_categories_and_finds_a_planted_signal(raw):
    raw["income"] = np.where(raw[s.TARGET] == 1, 45.0, raw["income"])
    dev, _ = split(clean(raw))
    train, test = dev[dev[s.TIME] < 4], dev[dev[s.TIME] == 4]
    p = predict(fit(train, SMALL), test)
    y = test[s.TARGET].to_numpy()
    assert ((p >= 0) & (p <= 1)).all()
    assert p[y == 1].mean() > 2 * p[y == 0].mean()


def test_model_uses_exactly_the_columns_it_was_given(raw):
    dev, _ = split(clean(raw))
    model = fit(dev, SMALL, MODEL_COLUMNS)
    assert model.feature_name_ == MODEL_COLUMNS
    assert not {s.TIME, s.TARGET, *CALENDAR} & set(MODEL_COLUMNS)


def test_check_month_had_no_say_in_the_settings():
    assert CHECK_MONTH not in TUNE_MONTHS and CHECK_MONTH in s.DEV_MONTHS


def test_true_probabilities_have_almost_no_calibration_error():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.2, 200_000)
    y = (rng.random(len(p)) < p).astype(int)
    assert calibration_error(y, p) < 0.003
    assert calibration_error(y, p / 2) == pytest.approx(0.05, abs=0.005)


def test_groups_are_equally_large_even_with_equal_scores():
    t = reliability(np.zeros(1000), np.zeros(1000))
    assert len(t) == 10 and (t.applicants == 100).all()
