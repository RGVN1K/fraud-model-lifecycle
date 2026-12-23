"""
Step 7: the model goes live. Does it get worse with age, and does retraining pay?

    python -m lifecycle.aging

Two things are easy to mix up here. A retrained model is usually newer AND has seen more data. So the
first table trains every model on exactly one month: then only the age differs.

From here on the model does not see the customer's age (the choice made after step 6).
"""
import numpy as np
import pandas as pd

from lifecycle import schema as s
from lifecycle.boosting import MODEL_COLUMNS, fit, predict
from lifecycle.data import load, split
from lifecycle.evaluate import interval_of_gain, tpr_at_fpr
from lifecycle.explore import REPORTS, to_markdown
from lifecycle.fairness import RATIO
from lifecycle.threshold import break_even, cost, saving

LIVE_COLUMNS = [c for c in MODEL_COLUMNS if c != "customer_age"]
LAST = max(s.DEV_MONTHS)
# A fraud is discovered weeks or months after the account was opened. We assume that the answers of a
# month are complete one month later: a model for month m can learn from month m-2 and earlier.
DELAY = 1
LIVE_MONTHS = range(DELAY + 2, LAST + 1)  # earlier, "retrained" and "never retrained" are the same model


class Models:
    """Trains a model for a set of months once and remembers its scores."""

    def __init__(self, dev: pd.DataFrame, params: dict | None = None):
        self.months = {m: g for m, g in dev.groupby(s.TIME)}
        self.params, self.known = params, {}

    def score(self, train: tuple[int, ...], month: int) -> np.ndarray:
        if month in train:
            raise ValueError("a model must not be judged on a month it learned from")
        return self.score_rows(train, self.months[month])

    def score_rows(self, train: tuple[int, ...], rows: pd.DataFrame) -> np.ndarray:
        if train not in self.known:
            self.known[train] = fit(pd.concat([self.months[m] for m in train]), self.params, LIVE_COLUMNS)
        return predict(self.known[train], rows)

    def answers(self, month: int) -> np.ndarray:
        return self.months[month][s.TARGET].to_numpy()


def by_age(models: Models) -> pd.DataFrame:
    """Rows: the single month a model learned from. Columns: the later month it is used in."""
    rows = []
    for k in range(LAST):
        row = {"trained_on": f"month {k}"}
        for m in range(1, LAST + 1):
            row[f"in_month_{m}"] = tpr_at_fpr(models.answers(m), models.score((k,), m)) if m > k else ""
        rows.append(row)
    return pd.DataFrame(rows)


def old_against_fresh(models: Models) -> pd.DataFrame:
    """Same amount of data, different age: is the difference more than noise?"""
    rows = []
    for m in range(2, LAST + 1):
        y, old, fresh = models.answers(m), models.score((0,), m), models.score((m - 1,), m)
        low, high = interval_of_gain(y, old, fresh)
        rows.append({"month": m, "months_older": m - 1, "old": tpr_at_fpr(y, old), "fresh": tpr_at_fpr(y, fresh),
                     "gain_of_fresh": tpr_at_fpr(y, fresh) - tpr_at_fpr(y, old), "low": low, "high": high})
    return pd.DataFrame(rows)


def training_months(strategy: str, month: int) -> tuple[int, ...]:
    """Which months may a model learn from, if it has to decide in `month`?"""
    known = month - DELAY  # answers exist for the months before this one
    return {"never retrain": (0,), "retrain, latest month only": (known - 1,),
            "retrain, all known months": tuple(range(known)),
            "retrain, if answers came at once": tuple(range(month))}[strategy]


STRATEGIES = ["never retrain", "retrain, latest month only", "retrain, all known months",
              "retrain, if answers came at once"]


def strategies(models: Models) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The same months lived through four times. Everybody above the break-even risk of step 5 is stopped."""
    rows, kept = [], {}
    for name in STRATEGIES:
        for m in LIVE_MONTHS:
            y, p = models.answers(m), models.score(training_months(name, m), m)
            stop = p > break_even(RATIO)
            kept[name, m] = y, stop
            rows.append({"strategy": name, "month": m, "tpr_at_5fpr": tpr_at_fpr(y, p),
                         "cost_per_1000": cost(y, stop, RATIO), "expected_frauds": p.sum(),
                         "real_frauds": int(y.sum()), "expected_by_real": p.sum() / y.sum()})
    total, y = [], np.concatenate([kept[STRATEGIES[0], m][0] for m in LIVE_MONTHS])
    first = np.concatenate([kept[STRATEGIES[0], m][1] for m in LIVE_MONTHS])
    for name in STRATEGIES:
        stop = np.concatenate([kept[name, m][1] for m in LIVE_MONTHS])
        gain, low, high = saving(y, first, stop, RATIO)
        total.append({"strategy": name, "cost_per_1000": cost(y, stop, RATIO), "saving": gain, "low": low,
                      "high": high})
    return pd.DataFrame(rows), pd.DataFrame(total)


def main() -> None:
    dev, _ = split(load())
    models = Models(dev)
    monthly, total = strategies(models)
    parts = [("Share of frauds caught (5% false alarms), models trained on one month each", by_age(models)),
             ("The oldest model against the freshest, same amount of data", old_against_fresh(models)),
             (f"Four strategies, months {LIVE_MONTHS[0]}-{LAST} together (one missed fraud = {RATIO} honest customers)",
              total), ("Month by month", monthly)]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "aging.md").write_text("# Does the model get worse with age?\n\n" + "\n\n".join(
        f"## {title}\n\n{to_markdown(t)}" for title, t in parts) + "\n", encoding="utf-8")
    for title, t in parts:
        print(f"\n{title}\n{t.round(4).to_string(index=False)}")
    print(f"\nSaved: {REPORTS / 'aging.md'}")


if __name__ == "__main__":
    main()
