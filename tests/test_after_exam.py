from lifecycle import schema as s
from lifecycle.after_exam import two_by_two
from lifecycle.aging import Models
from lifecycle.data import clean


def test_every_model_meets_every_rule_and_shares_are_equal(raw):
    models = Models(clean(raw), {"n_estimators": 10, "num_leaves": 4, "min_child_samples": 20})
    table, answers = two_by_two(models, tuple(s.TEST_MONTHS))
    assert len(table) == len(answers) == 4
    by_share = table[table.decision == "riskiest 5%"].stopped
    assert abs(by_share.max() - by_share.min()) <= 0.02 * sum(len(models.months[m]) for m in s.TEST_MONTHS)
