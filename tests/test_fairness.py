import numpy as np
import pandas as pd
import pytest

from lifecycle import schema as s
from lifecycle.boosting import MODEL_COLUMNS, fit
from lifecycle.data import clean, split
from lifecycle.fairness import by_group, contributions, equal_alarm_limits, group_of, importance, reasons

SMALL = {"n_estimators": 20, "num_leaves": 4, "min_child_samples": 20}


@pytest.fixture
def trained(raw):
    raw["income"] = np.where(raw[s.TARGET] == 1, 45.0, raw["income"] / 2)  # a signal we planted ourselves
    dev, _ = split(clean(raw))
    return fit(dev, SMALL, MODEL_COLUMNS), dev


def test_pushes_add_up_to_the_score(trained):
    model, dev = trained
    raw_score = model.predict_proba(dev[MODEL_COLUMNS], raw_score=True)
    rest = raw_score - contributions(model, dev).sum(axis=1).to_numpy()
    assert np.allclose(rest, rest[0])  # what is left is the same for everybody: the average applicant


def test_the_planted_signal_is_found_and_given_as_the_reason(trained):
    model, dev = trained
    assert importance(model, dev).iloc[0].column == "income"
    fraud = dev[dev[s.TARGET] == 1].iloc[[0]]
    assert reasons(model, fraud)[0] == "income = 45.0"


def test_rates_per_group_by_hand():
    y = [0, 0, 0, 0, 1, 0, 0, 1, 1]
    stop = [True, False, False, False, True, True, False, True, False]
    t = by_group(y, stop, ["a"] * 5 + ["b"] * 4).set_index("group")
    assert t.false_alarms.to_dict() == {"a": 0.25, "b": 0.5}
    assert t.caught.to_dict() == {"a": 1.0, "b": 0.5}
    assert t.fraud_among_stopped.to_dict() == {"a": 0.5, "b": 0.5}


def test_limits_per_group_make_false_alarms_equal():
    rng = np.random.default_rng(0)
    group = np.repeat(["old", "young"], [5000, 20000])
    y = (rng.random(25000) < 0.02).astype(int)
    p = rng.random(25000) + np.where(group == "old", 0.5, 0) + y  # honest old people score higher
    limits = equal_alarm_limits(y, p, group, 0.05)
    t = by_group(y, p > pd.Series(group).map(limits).to_numpy(), group)
    assert limits["old"] > limits["young"]
    assert t.false_alarms.to_numpy() == pytest.approx([0.05, 0.05], abs=0.001)


def test_fifty_belongs_to_the_older_group():
    assert list(group_of(pd.DataFrame({"customer_age": [40, 50, 60]}))) == ["under 50", "50 and older", "50 and older"]
