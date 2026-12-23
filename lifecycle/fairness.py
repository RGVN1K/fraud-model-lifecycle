"""
Step 6: what does the model look at, and does it treat honest customers of all ages alike?

    python -m lifecycle.fairness

A false alarm hurts an honest person: they can't open an account. So the question is whether honest
people of one age group are stopped more often than those of another. The dataset's authors measure the
same thing and call it predictive equality: the false alarm rate (FPR) of the groups should be equal.
"""
import numpy as np
import pandas as pd

from lifecycle import schema as s
from lifecycle.boosting import CHECK_MONTH, MODEL_COLUMNS, fit, predict
from lifecycle.data import load, split
from lifecycle.evaluate import tpr_at_fpr
from lifecycle.explore import REPORTS, to_markdown
from lifecycle.threshold import cheapest_threshold, cost, saving

RATIO = 20      # one missed fraud = 20 honest customers stopped: our main assumption since step 5
OLDER_FROM = 50


def contributions(model, data: pd.DataFrame) -> pd.DataFrame:
    """
    SHAP values: how far each column pushed each applicant's score up (+) or down (-), compared with the
    average applicant. For one person the pushes add up exactly to the score (on the log-odds scale).
    """
    columns = model.feature_name_
    return pd.DataFrame(model.predict_proba(data[columns], pred_contrib=True)[:, :-1], columns=columns,
                        index=data.index)


def reasons(model, person: pd.DataFrame, top: int = 3) -> list[str]:
    """
    The strongest reasons for stopping one applicant, for the employee who has to check the case.
    Used by the web service (step 9). Nothing is saved here: a real row must not end up in a report.
    """
    push = contributions(model, person).iloc[0].sort_values(ascending=False)
    return [f"{col} = {person.iloc[0][col]}" for col in push[push > 0].index[:top]]


def importance(model, test: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """
    Two views, because each can mislead alone:
    - average_push: how strongly the model uses the column (SHAP)
    - lost_tpr    : how much worse it catches fraud when the column is shuffled, so it says nothing any more
    """
    push = contributions(model, test).abs().mean().sort_values(ascending=False).head(top)
    y, rng = test[s.TARGET], np.random.default_rng(0)
    full = tpr_at_fpr(y, predict(model, test))
    rows = []
    for col, value in push.items():
        shuffled = test.assign(**{col: test[col].iloc[rng.permutation(len(test))].array})
        rows.append({"column": col, "average_push": value, "lost_tpr": full - tpr_at_fpr(y, predict(model, shuffled))})
    return pd.DataFrame(rows)


def age_rank(model, test: pd.DataFrame) -> int:
    push = contributions(model, test).abs().mean().sort_values(ascending=False)
    return list(push.index).index("customer_age") + 1


def group_of(data: pd.DataFrame) -> np.ndarray:
    return np.where(data["customer_age"] >= OLDER_FROM, "50 and older", "under 50")


def by_group(y, stop, group) -> pd.DataFrame:
    """
    False alarms (FPR) and caught frauds (TPR) per group, with a 95% interval for the false alarms.
    fraud_among_stopped is the other side of the question: is a stop equally justified in each group?
    When the groups have different fraud rates, both can't be equal at once, so somebody has to choose.
    """
    t = pd.DataFrame({"y": np.asarray(y), "stop": np.asarray(stop), "group": np.asarray(group)})
    rows = []
    for name, g in t.groupby("group"):
        honest, fraud = g[g.y == 0], g[g.y == 1]
        fpr = honest.stop.mean()
        half = 1.96 * np.sqrt(fpr * (1 - fpr) / len(honest))
        rows.append({"group": name, "applicants": len(g), "fraud_rate": g.y.mean(), "false_alarms": fpr,
                     "low": fpr - half, "high": fpr + half, "caught": fraud.stop.mean() if len(fraud) else np.nan,
                     "fraud_among_stopped": g[g.stop].y.mean() if g.stop.any() else np.nan})
    return pd.DataFrame(rows)


def equal_alarm_limits(y, p, group, fpr: float) -> dict[str, float]:
    """One threshold per group, so that the same share of honest people is stopped in each."""
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    return {g: float(np.quantile(p[(group == g) & (y == 0)], 1 - fpr)) for g in np.unique(group)}


def rules(dev: pd.DataFrame) -> tuple[dict, pd.DataFrame, object]:
    """
    Three ways to decide in the check month. Models learn from months 0-3, thresholds from month 4:
    - one threshold for everybody
    - the same, but the model never sees the age
    - one threshold per age group, set so that false alarms are equal. In total it stops as many honest
      people as the first rule did on month 4.
    """
    train = dev[dev[s.TIME] < CHECK_MONTH - 1]
    choose, test = dev[dev[s.TIME] == CHECK_MONTH - 1], dev[dev[s.TIME] == CHECK_MONTH]
    y0, stops = choose[s.TARGET].to_numpy(), {}

    model = fit(train, columns=MODEL_COLUMNS)
    p0, p = predict(model, choose), predict(model, test)
    limit = cheapest_threshold(y0, p0, RATIO)
    stops["one threshold"] = p >= limit

    blind = fit(train, columns=[c for c in MODEL_COLUMNS if c != "customer_age"])
    stops["model without age"] = predict(blind, test) >= cheapest_threshold(y0, predict(blind, choose), RATIO)

    limits = equal_alarm_limits(y0, p0, group_of(choose), (p0 >= limit)[y0 == 0].mean())
    stops["threshold per group"] = p > pd.Series(group_of(test)).map(limits).to_numpy()
    return stops, test, model


def compare(stops: dict, test: pd.DataFrame) -> pd.DataFrame:
    y, group, first = test[s.TARGET].to_numpy(), group_of(test), stops["one threshold"]
    rows = []
    for name, stop in stops.items():
        g = by_group(y, stop, group).set_index("group")
        old, young = g.false_alarms["50 and older"], g.false_alarms["under 50"]
        gain, low, high = saving(y, first, stop, RATIO)
        rows.append({"rule": name, "false_alarms_50plus": old, "false_alarms_under_50": young,
                     "times_higher": old / young, "frauds_caught": int(y[stop].sum()),
                     "honest_stopped": int((1 - y[stop]).sum()), "cost_per_1000": cost(y, stop, RATIO),
                     "extra_cost": 0.0 - gain, "low": 0.0 - high, "high": 0.0 - low})
    return pd.DataFrame(rows)


def main() -> None:
    dev, _ = split(load())
    stops, test, model = rules(dev)
    y, group = test[s.TARGET], group_of(test)
    decade = test["customer_age"].clip(upper=70).astype(int).astype(str) + np.where(test["customer_age"] >= 70, "+", "s")
    parts = [("What the model looks at", importance(model, test)),
             ("One threshold, by age", by_group(y, stops["one threshold"], decade)),
             ("Three rules (month 5, one missed fraud = 20 honest customers)", compare(stops, test)),
             ("Threshold per group, in detail", by_group(y, stops["threshold per group"], group)),
             ("One threshold, in detail", by_group(y, stops["one threshold"], group))]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "fairness.md").write_text("# What the model looks at, and who pays for its mistakes\n\n" + "\n\n".join(
        f"## {title}\n\n{to_markdown(t)}" for title, t in parts) + "\n", encoding="utf-8")
    print(f"customer_age is number {age_rank(model, test)} of {len(MODEL_COLUMNS)} columns by average push")
    for title, t in parts:
        print(f"\n{title}\n{t.round(4).to_string(index=False)}")
    print(f"\nSaved: {REPORTS / 'fairness.md'}")


if __name__ == "__main__":
    main()
