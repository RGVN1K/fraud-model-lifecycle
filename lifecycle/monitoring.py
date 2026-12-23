"""
Step 8: an alarm for a live model. Does it ring when something is wrong, and only then?

    python -m lifecycle.monitoring

The answers (fraud or not) arrive late, so the first alarms can only look at what is known at once:
the applications and the model's scores. Real months show how these alarms behave in normal times.
Faults we build ourselves show what they can and can't see, because there we know what went wrong.
"""
import numpy as np
import pandas as pd

from lifecycle import schema as s
from lifecycle.aging import LAST, LIVE_COLUMNS, Models
from lifecycle.boosting import CALENDAR
from lifecycle.data import load, split
from lifecycle.evaluate import interval_of_gain, tpr_at_fpr
from lifecycle.explore import REPORTS, psi, to_markdown
from lifecycle.fairness import RATIO
from lifecycle.threshold import break_even, cost, saving

# The first two are the usual rules of thumb for PSI, the third is a round number of our own.
INPUT_LIMIT = 0.25    # one column changed a lot
SCORE_LIMIT = 0.10    # the scores as a whole changed
CHANGE_LIMIT = 0.25   # a quarter more or fewer people stopped than in the reference month


# Set after seeing that this number moves by up to 4 points between normal months, so it is a proposal
# for later months and not a tested result.
RANKING_LIMIT = 0.10


def column_changes(before: pd.DataFrame, now: pd.DataFrame, columns: list[str]) -> pd.Series:
    return pd.Series({c: psi(before[c], now[c]) for c in columns}).sort_values(ascending=False)


def indicators(before: pd.DataFrame, p_before, now: pd.DataFrame, p_now) -> dict:
    """Everything here is known on the last day of the month, without a single answer."""
    limit = break_even(RATIO)
    change = column_changes(before, now, LIVE_COLUMNS)
    stopped, stopped_before = np.mean(p_now > limit), np.mean(p_before > limit)
    return {"most_changed_column": change.index[0], "input_psi": change.iloc[0],
            "score_psi": psi(pd.Series(p_before), pd.Series(p_now)), "stopped": stopped,
            "stopped_change": stopped / stopped_before - 1}


def rings(row: dict) -> dict:
    return {"input_alarm": row["input_psi"] > INPUT_LIMIT, "score_alarm": row["score_psi"] > SCORE_LIMIT,
            "stopped_alarm": abs(row["stopped_change"]) > CHANGE_LIMIT}


def real_months(models: Models) -> pd.DataFrame:
    """The model of month 0 in its later months. Reference: month 1, its first month in use."""
    before, p_before = models.months[1], models.score((0,), 1)
    rows = []
    for m in range(2, LAST + 1):
        now, p, y = models.months[m], models.score((0,), m), models.answers(m)
        row = indicators(before, p_before, now, p)
        fresh = models.score((m - 1,), m)
        low, high = interval_of_gain(y, p, fresh)
        rows.append({"month": m, **row, **rings(row), "expected_by_real": p.sum() / y.sum(),
                     "fresh_model_gain": tpr_at_fpr(y, fresh) - tpr_at_fpr(y, p), "low": low, "high": high})
    return pd.DataFrame(rows)


def fixed_share(models: Models) -> pd.DataFrame:
    """
    What to do when the "stopped" alarm rings? The order of the applicants is still good, only the
    probabilities moved. So try the simplest repair: ignore the probabilities and stop the same share of
    applicants as in the reference month, riskiest first. This needs no answers and no new model.
    """
    limit = break_even(RATIO)
    share = np.mean(models.score((0,), 1) > limit)
    rows = []
    for m in range(2, LAST + 1):
        y, p = models.answers(m), models.score((0,), m)
        same_share = p > np.quantile(p, 1 - share)
        gain, low, high = saving(y, p > limit, same_share, RATIO)
        rows.append({"month": m, "stopped_by_probability": np.mean(p > limit), "stopped_by_share": same_share.mean(),
                     "cost_by_probability": cost(y, p > limit, RATIO), "cost_by_share": cost(y, same_share, RATIO),
                     "saving": gain, "low": low, "high": high})
    return pd.DataFrame(rows)


def broken_column(month: pd.DataFrame, rng) -> pd.DataFrame:
    """A form update goes wrong: the home phone is no longer checked and always counts as invalid."""
    return month.assign(phone_home_valid=0)


def harmless_campaign(month: pd.DataFrame, rng) -> pd.DataFrame:
    """An advertisement for young people: twice as many applicants under 30, nothing else changes."""
    young = month[month["customer_age"] < 30]
    return pd.concat([month, young.sample(len(young), random_state=0)], ignore_index=True)


def new_tactic(month: pd.DataFrame, rng) -> pd.DataFrame:
    """Half of the fraudsters learn to fill in the form exactly like an honest customer."""
    month = month.reset_index(drop=True)
    fraud, honest = np.flatnonzero(month[s.TARGET] == 1), np.flatnonzero(month[s.TARGET] == 0)
    changed = rng.choice(fraud, len(fraud) // 2, replace=False)
    source = np.arange(len(month))
    source[changed] = rng.choice(honest, len(changed), replace=False)
    copied = month.iloc[source].reset_index(drop=True)
    return copied.assign(**{s.TARGET: month[s.TARGET], s.TIME: month[s.TIME]})


SCENARIOS = {"nothing (the real month 5)": lambda month, rng: month, "broken column": broken_column,
             "harmless campaign": harmless_campaign, "new fraud tactic": new_tactic}


def faults(models: Models) -> pd.DataFrame:
    """Month 5, once as it was and three times changed by us. The model learned from months 0-3."""
    train, month = tuple(range(LAST - 1)), models.months[LAST]
    before, p_before = models.months[LAST - 1], models.score(train, LAST - 1)
    rows = []
    for name, change in SCENARIOS.items():
        now = change(month, np.random.default_rng(0))
        p, y = models.score_rows(train, now), now[s.TARGET].to_numpy()
        row = indicators(before, p_before, now, p)
        rows.append({"what_happened": name, **row, **rings(row), "tpr_at_5fpr": tpr_at_fpr(y, p),
                     "caught": (p > break_even(RATIO))[y == 1].mean(),
                     "honest_stopped": (p > break_even(RATIO))[y == 0].mean(),
                     "cost_per_1000": cost(y, p > break_even(RATIO), RATIO)})
    return pd.DataFrame(rows)


def late_alarm(models: Models) -> pd.DataFrame:
    """
    Alarms that need the answers, compared with the month before, whose answers are known too:
    - chance_alarm : the share of frauds caught fell by more than chance allows (95%)
    - ranking_alarm: the ranking (TPR at 5% false alarms) fell by more than RANKING_LIMIT
    The first one rings in a normal month as well: real months differ, and with 1,400 frauds even a small
    difference is "significant". That is why the second one asks for a drop that matters.
    """
    train, month = tuple(range(LAST - 1)), models.months[LAST]
    limit = break_even(RATIO)
    y0, p0 = models.answers(LAST - 1), models.score(train, LAST - 1)
    usual, ranking = (p0 > limit)[y0 == 1], tpr_at_fpr(y0, p0)
    rows = []
    for name, change in SCENARIOS.items():
        now = change(month, np.random.default_rng(0))
        y, p = now[s.TARGET].to_numpy(), models.score_rows(train, now)
        caught, fall = (p > limit)[y == 1], ranking - tpr_at_fpr(y, p)
        a, b = usual.mean(), caught.mean()
        half = 1.96 * np.sqrt(a * (1 - a) / len(usual) + b * (1 - b) / len(caught))
        rows.append({"what_happened": name, "caught_month_4": a, "caught_month_5": b, "change": b - a,
                     "low": b - a - half, "high": b - a + half, "chance_alarm": b - a + half < 0, "ranking_change": -fall,
                     "ranking_alarm": fall > RANKING_LIMIT})
    return pd.DataFrame(rows)


def main() -> None:
    dev, _ = split(load())
    models = Models(dev)
    unused = column_changes(models.months[1], models.months[LAST], CALENDAR).rename("psi").rename_axis("column")
    parts = [("Real months: what the alarms say and what was really wrong", real_months(models)),
             ("Columns the model does not use, month 1 to month 5", unused.reset_index()),
             ("When the stopped alarm rings: keep the share of stopped applicants fixed", fixed_share(models)),
             ("Faults we built into month 5: alarms without answers", faults(models)),
             ("The same faults once the answers have arrived", late_alarm(models))]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "monitoring.md").write_text("# Do the alarms ring at the right time?\n\n" + "\n\n".join(
        f"## {title}\n\n{to_markdown(t)}" for title, t in parts) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    for title, t in parts:
        print(f"\n{title}\n{t.round(4).T.to_string() if len(t.columns) > 8 else t.round(4).to_string(index=False)}")
    print(f"\nSaved: {REPORTS / 'monitoring.md'}")


if __name__ == "__main__":
    main()
