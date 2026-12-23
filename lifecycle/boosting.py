"""
Step 4: gradient boosting. Is a stronger model really better here, and are its probabilities true?

    python -m lifecycle.boosting --tune   # tries 16 settings on months 3 and 4 (about 10 minutes)
    python -m lifecycle.boosting          # measures the chosen setting (a few minutes)

Gradient boosting adds up hundreds of small decision trees; each one corrects what is still wrong.
It needs less preparation than logistic regression: gaps and categories are used as they are.
"""
import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

from lifecycle import schema as s
from lifecycle.baselines import USED, logistic
from lifecycle.data import load, split
from lifecycle.evaluate import interval, interval_of_gain, rolling, tpr_at_fpr
from lifecycle.explore import REPORTS, to_markdown

TUNE_MONTHS = (3, 4)  # settings are chosen here
CHECK_MONTH = 5       # and checked here, on a month that had no say in the choice
CALENDAR = ["velocity_6h", "velocity_24h", "velocity_4w"]  # change most over time, see step 2

# Used from step 5 on. Leaving the calendar columns out costs nothing (see reports/boosting.md), and a
# model that doesn't look at them can't be upset when they change.
MODEL_COLUMNS = [c for c in USED if c not in CALENDAR]

# Best of the 16 settings in reports/tuning.md, but the first four are equal within the noise. This one
# was my first guess, tried by hand on month 5 too, so the honest final word belongs to months 6 and 7.
PARAMS = {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 8, "min_child_samples": 200}


def fit(train: pd.DataFrame, params: dict | None = None, columns: list[str] | None = None) -> LGBMClassifier:
    # No class weights: they would not change the order much, but they would ruin the probabilities.
    model = LGBMClassifier(random_state=0, verbose=-1, **(PARAMS if params is None else params))
    return model.fit(train[columns or USED], train[s.TARGET])


def predict(model: LGBMClassifier, data: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(data[model.feature_name_])[:, 1]


def random_params(rng: np.random.Generator) -> dict:
    return {"n_estimators": int(rng.choice([200, 400, 800, 1200])),
            "learning_rate": float(rng.choice([0.02, 0.03, 0.05, 0.1])),
            "num_leaves": int(rng.choice([4, 8, 16, 32, 64])),
            "min_child_samples": int(rng.choice([20, 100, 200, 500])),
            "colsample_bytree": float(rng.choice([0.3, 0.6, 1.0])),
            "reg_lambda": float(rng.choice([0, 1, 10]))}


def tune(dev: pd.DataFrame, tries: int = 16) -> pd.DataFrame:
    """Random settings, judged by their average on the tuning months only."""
    folds = [(m, train, test) for m, train, test in rolling(dev) if m in TUNE_MONTHS]
    rng, rows = np.random.default_rng(0), []
    for params in [PARAMS] + [random_params(rng) for _ in range(tries - 1)]:
        scores = {f"month_{m}": tpr_at_fpr(test[s.TARGET], predict(fit(train, params), test))
                  for m, train, test in folds}
        rows.append({**{"colsample_bytree": 1.0, "reg_lambda": 0.0}, **params, **scores,
                     "average": float(np.mean(list(scores.values())))})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows).sort_values("average", ascending=False, ignore_index=True)


def against_logistic(dev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, train, test in rolling(dev):
        y, old, new = test[s.TARGET], logistic(train, test), predict(fit(train), test)
        low, high = interval(y, new)
        gain_low, gain_high = interval_of_gain(y, old, new)
        a, b = tpr_at_fpr(y, old), tpr_at_fpr(y, new)
        rows.append({"month": m, "used_for": "tuning" if m in TUNE_MONTHS else "check", "logistic": a, "boosting": b,
                     "low": low, "high": high, "gain": b - a, "gain_low": gain_low, "gain_high": gain_high})
    return pd.DataFrame(rows)


def without_calendar(dev: pd.DataFrame) -> pd.DataFrame:
    """Does the model lose anything when it can't see the columns that behave like a calendar?"""
    rows = []
    for m, train, test in rolling(dev):
        y, every, fewer = test[s.TARGET], predict(fit(train), test), predict(fit(train, columns=MODEL_COLUMNS), test)
        low, high = interval_of_gain(y, every, fewer)
        a, b = tpr_at_fpr(y, every), tpr_at_fpr(y, fewer)
        rows.append({"month": m, "all_columns": a, "without_calendar": b, "gain": b - a, "low": low, "high": high})
    return pd.DataFrame(rows)


def mixed_months(dev: pd.DataFrame) -> pd.DataFrame:
    """The experiment of step 3 again, with a model that is able to use the calendar columns."""
    rows = []
    for m, past, month in rolling(dev):
        seen, test = train_test_split(month, test_size=0.5, random_state=0, stratify=month[s.TARGET])
        everything = pd.concat([dev[dev[s.TIME] != m], seen])
        mixed = everything.sample(min(len(past), len(everything)), random_state=0)
        y, honest, cheat = test[s.TARGET], predict(fit(past), test), predict(fit(mixed), test)
        low, high = interval_of_gain(y, honest, cheat)
        a, b = tpr_at_fpr(y, honest), tpr_at_fpr(y, cheat)
        rows.append({"month": m, "past_only": a, "mixed": b, "gain": b - a, "low": low, "high": high})
    return pd.DataFrame(rows)


def reliability(y, p, groups: int = 10) -> pd.DataFrame:
    """Sort applicants into ten equally large groups by predicted risk: does 5% really mean 5 in 100?"""
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    t["group"] = pd.qcut(t.p.rank(method="first"), groups, labels=False) + 1
    return t.groupby("group").agg(applicants=("y", "size"), predicted=("p", "mean"), real=("y", "mean")).reset_index()


def calibration_error(y, p) -> float:
    """Average distance between predicted and real risk over the ten groups."""
    t = reliability(y, p)
    return float((t.predicted - t.real).abs().mean())


def calibration(dev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Two models for the check month:
    - raw       : trained on months 0-4, its probabilities used as they are
    - corrected : trained on months 0-3; month 4 teaches a curve that turns its scores into real risks
    """
    test = dev[dev[s.TIME] == CHECK_MONTH]
    before, last = dev[dev[s.TIME] < CHECK_MONTH - 1], dev[dev[s.TIME] == CHECK_MONTH - 1]
    raw = predict(fit(dev[dev[s.TIME] < CHECK_MONTH]), test)
    early = fit(before)
    curve = IsotonicRegression(out_of_bounds="clip").fit(predict(early, last), last[s.TARGET])
    corrected = curve.predict(predict(early, test))
    y = test[s.TARGET]
    table = pd.DataFrame([
        {"model": name, "predicted_average": p.mean(), "real_average": y.mean(), "expected_frauds": p.sum(),
         "real_frauds": int(y.sum()), "calibration_error": calibration_error(y, p), "tpr_at_5fpr": tpr_at_fpr(y, p)}
        for name, p in [("raw", raw), ("corrected", corrected)]])
    return table, reliability(y, raw)


def save(name: str, title: str, parts: list[tuple[str, pd.DataFrame]]) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / name).write_text(f"# {title}\n\n" + "\n\n".join(f"## {head}\n\n{to_markdown(t)}" for head, t in parts)
                                + "\n", encoding="utf-8")
    for head, t in parts:
        print(f"\n{head}\n{t.round(4).to_string(index=False)}")
    print(f"\nSaved: {REPORTS / name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    dev, _ = split(load())
    if args.tune:
        save("tuning.md", "Settings tried for gradient boosting (months 3 and 4 only)", [("Best first", tune(dev))])
        return
    summary, groups = calibration(dev)
    save("boosting.md", "Gradient boosting (each month predicted from all earlier months)", [
        ("Against logistic regression", against_logistic(dev)), ("Without the calendar columns", without_calendar(dev)),
        ("Past months only, or rows mixed from all months?", mixed_months(dev)),
        ("Are the probabilities true? (month 5)", summary), ("Raw model by risk group (month 5)", groups)])


if __name__ == "__main__":
    main()
