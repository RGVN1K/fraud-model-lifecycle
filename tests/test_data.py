import pytest

from lifecycle import schema as s
from lifecycle.data import check, clean, split


def test_schema_has_the_30_features_of_the_paper():
    assert len(s.FEATURES) == len(set(s.FEATURES)) == 30
    assert s.TIME not in s.FEATURES and s.TARGET not in s.FEATURES


def test_good_file_passes(raw):
    check(raw)


@pytest.mark.parametrize("spoil", [
    lambda d: d.drop(columns="income"),
    lambda d: d.assign(new_column=1),
    lambda d: d[d[s.TIME] < 7],
    lambda d: d.assign(fraud_bool=2),
    lambda d: d.assign(income=float("nan")),
])
def test_wrong_file_is_refused(raw, spoil):
    with pytest.raises(ValueError):
        check(spoil(raw))


def test_negative_becomes_missing_only_where_it_means_that(raw):
    raw["credit_risk_score"] = -50.0  # a real value: this score can be negative
    done = clean(raw)
    assert done["credit_risk_score"].notna().all()
    for col in s.NEGATIVE_MEANS_MISSING:
        assert (done[col].isna() == (raw[col] < 0)).all()
    assert len(done) == len(raw)


def test_no_month_is_on_both_sides(raw):
    dev, test = split(raw)
    assert dev[s.TIME].max() < test[s.TIME].min()
    assert len(dev) + len(test) == len(raw)
