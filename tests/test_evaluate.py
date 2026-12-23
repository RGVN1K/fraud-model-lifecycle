import numpy as np
import pytest

from lifecycle import schema as s
from lifecycle.baselines import MODELS, USED
from lifecycle.data import clean, split
from lifecycle.evaluate import interval, interval_of_gain, rolling, tpr_at_fpr

RNG = np.random.default_rng(0)
Y = np.r_[np.ones(500), np.zeros(9500)]


def test_perfect_useless_and_constant_scores():
    assert tpr_at_fpr(Y, Y) == 1.0
    assert tpr_at_fpr(Y, -Y) == pytest.approx(0.0)
    assert tpr_at_fpr(Y, np.zeros(len(Y))) == pytest.approx(0.05)  # stopping 5% at random catches 5%


def test_by_hand():
    # Of 20 honest applicants one may be stopped. Above it stand 2 of the 4 frauds.
    y = np.r_[1, 1, 0, 1, 1, np.zeros(19)]
    score = np.arange(len(y), 0, -1)
    assert tpr_at_fpr(y, score, fpr=0.049) == pytest.approx(0.5)


def test_interval_contains_the_value_and_shrinks_with_more_data():
    score = Y + RNG.normal(size=len(Y))
    low, high = interval(Y, score)
    assert low < tpr_at_fpr(Y, score) < high
    few = np.r_[0:50, 500:1450]
    a, b = interval(Y[few], score[few])
    assert b - a > high - low


def test_gain_interval_sees_a_real_gain_and_no_gain():
    weak, strong = Y + RNG.normal(size=len(Y)) * 2, Y * 2 + RNG.normal(size=len(Y))
    assert interval_of_gain(Y, weak, strong)[0] > 0
    assert interval_of_gain(Y, weak, weak) == (0.0, 0.0)


def test_training_months_always_come_before_the_test_month(raw):
    folds = list(rolling(split(clean(raw))[0]))
    assert [m for m, _, _ in folds] == [3, 4, 5]
    for m, train, test in folds:
        assert train[s.TIME].max() == m - 1
        assert set(test[s.TIME]) == {m}


@pytest.mark.parametrize("name", MODELS)
def test_every_baseline_gives_one_usable_score_per_applicant(raw, name):
    _, train, test = next(rolling(split(clean(raw))[0]))
    test = test.assign(device_os=test.device_os.cat.add_categories("new system"))
    test.iloc[0, test.columns.get_loc("device_os")] = "new system"  # production sees things training never did
    score = np.asarray(MODELS[name](train, test))
    assert len(score) == len(test) and np.isfinite(score).all()


def test_models_never_see_the_month_or_the_answer():
    assert s.TIME not in USED and s.TARGET not in USED
