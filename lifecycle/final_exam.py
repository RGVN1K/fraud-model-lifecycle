"""
The final exam on the locked months 6 and 7. It can be taken once. The rules are in FINAL_PLAN.md.

    python -m lifecycle.final_exam --rehearsal   # the same program on months 4 and 5, nothing is saved
    python -m lifecycle.final_exam               # the real one
"""
import argparse
import subprocess

import numpy as np
import pandas as pd

from lifecycle import schema as s
from lifecycle.aging import DELAY, LIVE_COLUMNS, Models
from lifecycle.baselines import logistic_pipeline
from lifecycle.data import ROOT, load
from lifecycle.evaluate import interval, interval_of_gain, tpr_at_fpr
from lifecycle.explore import REPORTS, to_markdown
from lifecycle.fairness import RATIO, by_group, group_of
from lifecycle.threshold import break_even, cost, saving

RESULT = REPORTS / "final_exam.md"
FIXED_SHARE = 0.05
MOST_AGING, LEAST_AGE_GAP = 0.03, 2.0  # limits of expectations 2 and 4


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def locked_rules() -> str:
    """Returns the commit that fixed the rules, or stops if they could still have been changed."""
    if RESULT.exists():
        raise SystemExit(f"The exam has already been taken, see {RESULT}. Taking it twice would make it worthless.")
    try:
        committed = git("log", "-1", "--format=%h", "--", "FINAL_PLAN.md")
        changed = git("status", "--porcelain", "--", "FINAL_PLAN.md", "lifecycle")
    except (OSError, subprocess.CalledProcessError):  # no git, or no commit at all yet
        committed, changed = "", ""
    if not committed or changed:
        raise SystemExit("Commit FINAL_PLAN.md and the folder lifecycle first. The rules must be fixed before the exam.")
    return git("log", "-1", "--format=%h, %cs", "--", "FINAL_PLAN.md")


def known_months(month: int) -> tuple[int, ...]:
    return tuple(range(month - DELAY))


def logistic_score(models: Models, month: int) -> np.ndarray:
    train = pd.concat([models.months[m] for m in known_months(month)])
    pipe = logistic_pipeline(LIVE_COLUMNS).fit(train[LIVE_COLUMNS], train[s.TARGET])
    return pipe.predict_proba(models.months[month][LIVE_COLUMNS])[:, 1]


def ranking(models: Models, months: tuple[int, ...]) -> pd.DataFrame:
    rows = []
    for m in months:
        y, main, simple = models.answers(m), models.score(known_months(m), m), logistic_score(models, m)
        old, fresh = models.score((0,), m), models.score((max(known_months(m)),), m)
        low, high = interval(y, main)
        gain_low, gain_high = interval_of_gain(y, simple, main)
        rows.append({"month": m, "frauds": int(y.sum()), "boosting": tpr_at_fpr(y, main), "low": low, "high": high,
                     "logistic": tpr_at_fpr(y, simple), "gain": tpr_at_fpr(y, main) - tpr_at_fpr(y, simple),
                     "gain_low": gain_low, "gain_high": gain_high, "month_0_only": tpr_at_fpr(y, old),
                     "newest_month_only": tpr_at_fpr(y, fresh), "expected_by_real": main.sum() / y.sum()})
    return pd.DataFrame(rows)


def decisions(models: Models, months: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both months together: what the rules cost, and who is stopped."""
    y = np.concatenate([models.answers(m) for m in months])
    limit = break_even(RATIO)
    main = [models.score(known_months(m), m) for m in months]
    stops = {"never retrained": np.concatenate([models.score((0,), m) > limit for m in months]),
             "retrained on all known months": np.concatenate([p > limit for p in main]),
             "retrained, riskiest 5% stopped": np.concatenate([p > np.quantile(p, 1 - FIXED_SHARE) for p in main]),
             "nobody stopped": np.zeros(len(y), dtype=bool)}
    rows = []
    for name, stop in stops.items():
        gain, low, high = saving(y, stops["never retrained"], stop, RATIO)
        rows.append({"rule": name, "stopped": int(stop.sum()), "frauds_caught": int(y[stop].sum()),
                     "honest_stopped": int((1 - y[stop]).sum()), "cost_per_1000": cost(y, stop, RATIO),
                     "saving": gain, "low": low, "high": high})
    group = np.concatenate([group_of(models.months[m]) for m in months])
    return pd.DataFrame(rows), by_group(y, stops["retrained on all known months"], group)


def verdict(rank: pd.DataFrame, rules: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """The four expectations, judged exactly as FINAL_PLAN.md says."""
    retrained = rules.set_index("rule").loc["retrained on all known months"]
    alarms = groups.set_index("group").false_alarms
    gap = alarms["50 and older"] / alarms["under 50"]
    behind = (rank.newest_month_only - rank.month_0_only).max()
    return pd.DataFrame([
        {"expectation": "1. boosting beats logistic regression", "measured": f"lowest gain_low {rank.gain_low.min():.4f}",
         "right": bool((rank.gain_low > 0).all())},
        {"expectation": "2. the ranking does not age", "measured": f"month 0 at most {behind:.4f} behind",
         "right": bool(behind <= MOST_AGING)},
        {"expectation": "3. retraining saves cost", "measured": f"{retrained.saving:.2f} ({retrained.low:.2f} to "
         f"{retrained.high:.2f}) per 1,000", "right": bool(retrained.low > 0)},
        {"expectation": "4. older honest customers are stopped more often", "measured": f"{gap:.2f} times",
         "right": bool(gap >= LEAST_AGE_GAP)}])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rehearsal", action="store_true")
    rehearsal = parser.parse_args().rehearsal
    rules_commit = "" if rehearsal else locked_rules()
    months = (4, 5) if rehearsal else tuple(s.TEST_MONTHS)
    data = load()
    models = Models(data[data[s.TIME] <= max(months)])
    rank = ranking(models, months)
    rules, groups = decisions(models, months)
    parts = [("Were we right?", verdict(rank, rules, groups)), ("Share of frauds caught at 5% false alarms", rank),
             ("Decisions, both months together", rules), ("False alarms by age, both months together", groups)]
    pd.set_option("display.width", 250)
    for title, t in parts:
        print(f"\n{title}\n{t.round(4).T.to_string() if len(t.columns) > 9 else t.round(4).to_string(index=False)}")
    if rehearsal:
        print("\nRehearsal on months 4 and 5. Nothing was saved, months 6 and 7 were not used.")
        return
    REPORTS.mkdir(exist_ok=True)
    RESULT.write_text(f"# Final exam on months 6 and 7\n\nRules fixed in commit {rules_commit}, see FINAL_PLAN.md. "
                      "Taken once.\n\n" + "\n\n".join(f"## {title}\n\n{to_markdown(t)}" for title, t in parts) + "\n",
                      encoding="utf-8")
    print(f"\nSaved: {RESULT}")


if __name__ == "__main__":
    main()
