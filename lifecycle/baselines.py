"""
Step 3: the bar that a stronger model has to clear.

    python -m lifecycle.baselines

1. Bank score  : sort applicants by credit_risk_score, a score the bank already has. No learning.
2. Two-way table: fraud rate per housing status and operating system. A rule a person could write down.
3. Logistic regression: a simple model that adds up the evidence of all columns.

It also answers a question about the method: how much better would the score look with a random split?
"""
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lifecycle import schema as s
from lifecycle.data import load, split
from lifecycle.evaluate import FIRST_TEST_MONTH, interval_of_gain, rolling, score_row, tpr_at_fpr
from lifecycle.explore import REPORTS, to_markdown

USED = [c for c in s.FEATURES if c != "device_fraud_count"]  # always 0 in this file: nothing to learn


def bank_score(train: pd.DataFrame, test: pd.DataFrame):
    return test["credit_risk_score"]


def two_way_table(train: pd.DataFrame, test: pd.DataFrame):
    keys = ["housing_status", "device_os"]
    rate = train.groupby(keys, observed=True)[s.TARGET].mean().rename("rate")
    return test[keys].merge(rate, left_on=keys, right_index=True, how="left")["rate"].fillna(train[s.TARGET].mean())


def logistic_pipeline(columns: list[str] = USED):
    """
    Logistic regression needs numbers without gaps on a similar scale:
    - gaps get the median, plus a yes/no column "was missing", because being missing is a signal here
    - numbers are put on the same scale, otherwise the penalty treats them unequally
    - each category becomes its own yes/no column; categories not seen before are ignored
    Everything is learned from the training months only, because it is inside the pipeline.
    """
    numbers = [c for c in s.NUMERIC if c in columns]
    return make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numbers),
            (OneHotEncoder(handle_unknown="ignore"), s.CATEGORICAL),
            remainder="passthrough"),
        LogisticRegression(max_iter=2000))


def logistic(train: pd.DataFrame, test: pd.DataFrame):
    model = logistic_pipeline().fit(train[USED], train[s.TARGET])
    return model.predict_proba(test[USED])[:, 1]


MODELS = {"bank score": bank_score, "two-way table": two_way_table, "logistic regression": logistic}


def compare(dev: pd.DataFrame) -> pd.DataFrame:
    rows = [score_row(name, m, test[s.TARGET], model(train, test))
            for m, train, test in rolling(dev) for name, model in MODELS.items()]
    return pd.DataFrame(rows).sort_values(["model", "month"], ignore_index=True)


def random_split_check(dev: pd.DataFrame) -> pd.DataFrame:
    """
    Same model, same test month, two ways to choose the training rows:
    - past only: all months before the test month, as in real life
    - mixed    : the same NUMBER of rows, drawn from all months, with half of the test month among them
    Both are scored on the same other half of the test month, so only the training rows differ.
    """
    rows = []
    for m in range(FIRST_TEST_MONTH, max(s.DEV_MONTHS) + 1):
        past, month = dev[dev[s.TIME] < m], dev[dev[s.TIME] == m]
        seen, test = train_test_split(month, test_size=0.5, random_state=0, stratify=month[s.TARGET])
        everything = pd.concat([dev[dev[s.TIME] != m], seen])
        mixed = everything.sample(min(len(past), len(everything)), random_state=0)
        y, honest_way, mixed_way = test[s.TARGET], logistic(past, test), logistic(mixed, test)
        low, high = interval_of_gain(y, honest_way, mixed_way)
        a, b = tpr_at_fpr(y, honest_way), tpr_at_fpr(y, mixed_way)
        rows.append({"month": m, "past_only": a, "mixed": b, "gain": b - a, "low": low, "high": high})
    return pd.DataFrame(rows)


def main() -> None:
    dev, _ = split(load())
    table, leak = compare(dev), random_split_check(dev)
    mean = table.groupby("model")[["tpr_at_5fpr", "auc", "avg_precision"]].mean().sort_values("tpr_at_5fpr")
    parts = [("Average of the test months", mean.reset_index()), ("Per test month", table),
             ("Past months only, or rows mixed from all months?", leak)]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "baselines.md").write_text("# Baselines (months 3-5, each trained on all earlier months)\n\n" + "\n\n".join(
        f"## {title}\n\n{to_markdown(t)}" for title, t in parts) + "\n", encoding="utf-8")
    for title, t in parts:
        print(f"\n{title}\n{t.round(4).to_string(index=False)}")
    print(f"\nSaved: {REPORTS / 'baselines.md'}")


if __name__ == "__main__":
    main()
