import pandas as pd
import pytest

from lifecycle import final_exam as exam
from lifecycle import schema as s
from lifecycle.aging import DELAY, Models
from lifecycle.data import clean

SMALL = {"n_estimators": 10, "num_leaves": 4, "min_child_samples": 20}


def fake_git(committed, changed):
    return lambda *args: committed if args[0] == "log" else changed


@pytest.mark.parametrize("committed, changed", [("", ""), ("abc123", " M lifecycle/aging.py")])
def test_no_exam_before_the_rules_are_fixed(monkeypatch, tmp_path, committed, changed):
    monkeypatch.setattr(exam, "RESULT", tmp_path / "missing.md")
    monkeypatch.setattr(exam, "git", fake_git(committed, changed))
    with pytest.raises(SystemExit, match="Commit"):
        exam.locked_rules()


def test_the_exam_can_not_be_repeated(monkeypatch, tmp_path):
    (tmp_path / "done.md").write_text("result")
    monkeypatch.setattr(exam, "RESULT", tmp_path / "done.md")
    monkeypatch.setattr(exam, "git", fake_git("abc123", ""))
    with pytest.raises(SystemExit, match="already"):
        exam.locked_rules()


def test_fixed_rules_open_the_exam(monkeypatch, tmp_path):
    monkeypatch.setattr(exam, "RESULT", tmp_path / "missing.md")
    monkeypatch.setattr(exam, "git", fake_git("abc123", ""))
    assert exam.locked_rules() == "abc123"


@pytest.mark.parametrize("month", s.TEST_MONTHS)
def test_training_stops_before_the_answers_that_are_still_missing(month):
    assert max(exam.known_months(month)) == month - DELAY - 1


def test_whole_exam_runs_on_random_data(raw):
    raw["customer_age"] *= 2  # the random ages end below 50, and both age groups are needed
    models, months = Models(clean(raw), SMALL), tuple(s.TEST_MONTHS)
    rank, (rules, groups) = exam.ranking(models, months), exam.decisions(models, months)
    assert list(rank.month) == [6, 7]
    assert len(exam.verdict(rank, rules, groups)) == 4
    assert rules.set_index("rule").loc["nobody stopped", "stopped"] == 0


def test_verdict_uses_the_limits_of_the_plan():
    rank = pd.DataFrame({"gain_low": [0.01, -0.01], "newest_month_only": [0.55, 0.50], "month_0_only": [0.53, 0.49]})
    rules = pd.DataFrame([{"rule": "retrained on all known months", "saving": 3.0, "low": 1.0, "high": 5.0}])
    groups = pd.DataFrame({"group": ["50 and older", "under 50"], "false_alarms": [0.05, 0.03]})
    assert list(exam.verdict(rank, rules, groups).right) == [False, True, True, False]
