import numpy as np
import pytest

from lifecycle.threshold import break_even, cheapest_threshold, cost, next_slice, saving

RNG = np.random.default_rng(0)
P = RNG.beta(0.3, 12, 100_000)  # true risks: most applicants are safe, a few are not
Y = (RNG.random(len(P)) < P).astype(int)


def test_cost_by_hand():
    # One honest customer stopped (1) and one fraud missed (20) among four applicants.
    assert cost([1, 1, 0, 0], np.array([True, False, True, False]), 20) == pytest.approx(21 / 4 * 1000)


def test_break_even_is_where_both_mistakes_cost_the_same():
    p = break_even(20)
    assert 1 - p == pytest.approx(20 * p)


@pytest.mark.parametrize("ratio", [5, 20, 100])
def test_with_true_probabilities_the_formula_is_as_good_as_searching(ratio):
    searched = cost(Y, P >= cheapest_threshold(Y, P, ratio), ratio)
    assert searched <= cost(Y, P > break_even(ratio), ratio) <= searched * 1.02


def test_search_equals_trying_every_threshold():
    y, p = Y[:300], np.round(P[:300], 2)  # rounded, so that many scores are equal
    everything = min(cost(y, p >= t, 20) for t in [*np.unique(p), np.inf])
    assert cost(y, p >= cheapest_threshold(y, p, 20), 20) == pytest.approx(everything)


def test_nobody_is_stopped_when_mistakes_are_not_worth_it():
    assert cheapest_threshold([0, 0, 1], [0.9, 0.8, 0.1], 0.5) == np.inf


def test_dearer_frauds_mean_more_people_stopped():
    limits = [cheapest_threshold(Y, P, r) for r in (5, 20, 100)]
    assert limits == sorted(limits, reverse=True)


def test_saving_is_the_difference_of_the_two_costs():
    old, new = P > 0.3, P > 0.05
    gain, low, high = saving(Y, old, new, 20)
    assert gain == pytest.approx(cost(Y, old, 20) - cost(Y, new, 20))
    assert low < gain < high


def test_slices_cover_the_riskiest_people_without_gaps():
    t = next_slice({5: (None, (Y, P))})
    assert (t.frauds + t.honest).sum() == round(len(P) * 0.15)
    assert t.honest_per_fraud.iloc[0] < t.honest_per_fraud.iloc[-1]
