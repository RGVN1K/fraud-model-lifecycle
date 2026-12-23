import numpy as np
import pytest

from lifecycle import schema as s
from lifecycle.aging import LAST, LIVE_COLUMNS, Models
from lifecycle.data import clean, split
from lifecycle.explore import psi
from lifecycle.monitoring import SCENARIOS, column_changes, faults, fixed_share, indicators, rings

SMALL = {"n_estimators": 10, "num_leaves": 4, "min_child_samples": 20}


@pytest.fixture
def models(raw):
    return Models(split(clean(raw))[0], SMALL)


def change(models, name):
    before = models.months[LAST]
    return before, SCENARIOS[name](before, np.random.default_rng(0))


def test_no_alarm_when_nothing_changed(models):
    month = models.months[LAST]
    p = models.score((0,), LAST)
    row = indicators(month, p, month, p)
    assert row["input_psi"] == row["score_psi"] == pytest.approx(0) and row["stopped_change"] == 0
    assert not any(rings(row).values())


def test_broken_column_is_named(models):
    before, now = change(models, "broken column")
    assert column_changes(before, now, LIVE_COLUMNS).index[0] == "phone_home_valid"


def test_campaign_adds_only_young_applicants(models):
    before, now = change(models, "harmless campaign")
    added = now.iloc[len(before):]
    assert len(added) > 0 and (added["customer_age"] < 30).all()


def test_new_tactic_changes_only_frauds_and_keeps_the_answers(models):
    before, now = change(models, "new fraud tactic")
    before = before.reset_index(drop=True)
    assert (now[s.TARGET] == before[s.TARGET]).all()
    honest = before[s.TARGET] == 0
    assert now[honest].equals(before[honest])
    moved = (now["income"] != before["income"])[~honest].mean()
    assert 0.3 < moved <= 0.5  # half of them copy somebody, who may have the same income


def test_new_tactic_hides_in_the_input_columns(models):
    before, now = change(models, "new fraud tactic")
    assert max(psi(before[c], now[c]) for c in LIVE_COLUMNS) < 0.02


def test_fixed_share_really_keeps_the_share(models):
    t = fixed_share(models)
    assert np.allclose(t.stopped_by_share, t.stopped_by_share.iloc[0], atol=0.03)


def test_every_scenario_is_reported(models):
    assert list(faults(models).what_happened) == list(SCENARIOS)
