import pytest

from lifecycle import schema as s
from lifecycle.aging import DELAY, LIVE_COLUMNS, LIVE_MONTHS, STRATEGIES, Models, strategies, training_months
from lifecycle.data import clean, split

SMALL = {"n_estimators": 10, "num_leaves": 4, "min_child_samples": 20}


@pytest.fixture
def models(raw):
    return Models(split(clean(raw))[0], SMALL)


@pytest.mark.parametrize("month", LIVE_MONTHS)
def test_no_strategy_learns_from_answers_that_have_not_arrived(month):
    for name in STRATEGIES:
        newest = max(training_months(name, month))
        assert newest < month if name == "retrain, if answers came at once" else newest < month - DELAY


def test_a_model_is_never_judged_on_its_own_training_month(models):
    with pytest.raises(ValueError):
        models.score((0, 1), 1)


def test_live_model_sees_neither_age_nor_month():
    assert not {"customer_age", s.TIME, s.TARGET} & set(LIVE_COLUMNS)


def test_strategies_share_the_same_months_and_the_first_saves_nothing_on_itself(models):
    monthly, total = strategies(models)
    assert (monthly.groupby("strategy").real_frauds.sum().nunique()) == 1
    assert total.iloc[0].saving == 0
    assert len(monthly) == len(STRATEGIES) * len(LIVE_MONTHS)
