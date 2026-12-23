"""
Step 5: which applications should be stopped? The answer depends on what each mistake costs.

    python -m lifecycle.threshold

The data has no amounts of money, so nothing here is in lira or dollars. The unit is "one honest
customer stopped". The only assumption is a ratio: how many honest customers is one missed fraud worth?
Nobody outside a bank knows it, so the step is done for several ratios instead of one invented number.
"""
import matplotlib
import numpy as np
import pandas as pd

from lifecycle import schema as s
from lifecycle.boosting import MODEL_COLUMNS, fit, predict
from lifecycle.data import load, split
from lifecycle.evaluate import MAX_FPR
from lifecycle.explore import REPORTS, to_markdown

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RATIOS = (5, 10, 20, 50, 100)
TEST_MONTHS = (4, 5)


def cost(y, stop, ratio: float) -> float:
    """Honest customers stopped + ratio x frauds missed, per 1,000 applicants."""
    y, stop = np.asarray(y), np.asarray(stop)
    return float(((stop & (y == 0)).sum() + ratio * (~stop & (y == 1)).sum()) / len(y) * 1000)


def saving(y, old, new, ratio: float) -> tuple[float, float, float]:
    """
    How much cheaper is rule `new` than rule `old`, per 1,000 applicants, with a 95% interval. Cost is an
    average over applicants, so the usual formula for the error of an average is enough here.
    """
    y, old, new = np.asarray(y), np.asarray(old), np.asarray(new)
    each = np.where(y == 1, ratio * (new.astype(int) - old.astype(int)), old.astype(int) - new.astype(int)) * 1000
    half = 1.96 * each.std(ddof=1) / np.sqrt(len(each))
    return float(each.mean()), float(each.mean() - half), float(each.mean() + half)


def break_even(ratio: float) -> float:
    """
    Stopping someone with fraud risk p costs (1 - p) on average, letting them through costs ratio x p.
    Stopping is cheaper as soon as p > 1 / (1 + ratio). This is only right if p is a true probability.
    """
    return 1 / (1 + ratio)


def cheapest_threshold(y, p, ratio: float) -> float:
    """Try every possible threshold on a month whose answers are known and keep the cheapest one."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    missed, honest = y.sum() - np.cumsum(y), np.cumsum(1 - y)
    total = np.r_[ratio * y.sum(), honest + ratio * missed].astype(float)  # position k: stop the first k
    can_cut = np.r_[True, p[:-1] != p[1:], True]  # equal scores can only be stopped together
    total[~can_cut] = np.inf
    k = int(np.argmin(total))
    return np.inf if k == 0 else float(p[k - 1])


def scores(dev: pd.DataFrame, month: int):
    """
    A model for `month` that never saw the month before it: that one is used to choose the threshold.
    Choosing it on training rows would be too optimistic, because the model already knows them.
    """
    model = fit(dev[dev[s.TIME] < month - 1], columns=MODEL_COLUMNS)
    choose, test = dev[dev[s.TIME] == month - 1], dev[dev[s.TIME] == month]
    return (choose[s.TARGET].to_numpy(), predict(model, choose)), (test[s.TARGET].to_numpy(), predict(model, test))


def compare(folds: dict) -> pd.DataFrame:
    """Four rules on a new month, next to stopping nobody and to the best rule known only afterwards."""
    rows = []
    for month, ((y0, p0), (y, p)) in folds.items():
        fixed = np.quantile(p0[y0 == 0], 1 - MAX_FPR)
        for ratio in RATIOS:
            learned, best = cheapest_threshold(y0, p0, ratio), cheapest_threshold(y, p, ratio)
            rows.append({"month": month, "ratio": ratio, "stop_nobody": cost(y, p > np.inf, ratio),
                         "stop_5pct": cost(y, p > fixed, ratio), "formula": cost(y, p > break_even(ratio), ratio),
                         "last_month": cost(y, p >= learned, ratio), "best_possible": cost(y, p >= best, ratio)})
    return pd.DataFrame(rows)


def savings(folds: dict) -> pd.DataFrame:
    """Is the rule learned on last month really cheaper, or was the new month just kind to it?"""
    rows = []
    for month, ((y0, p0), (y, p)) in folds.items():
        fixed = p > np.quantile(p0[y0 == 0], 1 - MAX_FPR)
        for ratio in RATIOS:
            learned = p >= cheapest_threshold(y0, p0, ratio)
            for name, other in [("stop 5%", fixed), ("formula", p > break_even(ratio))]:
                gain, low, high = saving(y, other, learned, ratio)
                rows.append({"month": month, "ratio": ratio, "compared_with": name, "saving": gain, "low": low,
                             "high": high})
    return pd.DataFrame(rows)


def consequences(folds: dict) -> pd.DataFrame:
    """What the rule learned from last month means for real people in the newest month."""
    (y0, p0), (y, p) = folds[max(folds)]
    rows = []
    for ratio in RATIOS:
        stop = p >= cheapest_threshold(y0, p0, ratio)
        ideal = p >= cheapest_threshold(y, p, ratio)
        rows.append({"ratio": ratio, "stopped": int(stop.sum()), "best_would_stop": int(ideal.sum()), "frauds_caught": int(y[stop].sum()),
                     "honest_stopped": int((1 - y[stop]).sum()), "caught_share": y[stop].sum() / y.sum(),
                     "honest_share": (1 - y[stop]).sum() / (1 - y).sum(),
                     "honest_per_fraud": (1 - y[stop]).sum() / max(y[stop].sum(), 1)})
    return pd.DataFrame(rows)


def next_slice(folds: dict, step: float = 0.01) -> pd.DataFrame:
    """
    Stop the riskiest 1% of applicants, then the next 1%, and so on. How many honest customers does each
    further slice cost per fraud it catches? The bank should go on while this is below its ratio.
    """
    _, (y, p) = folds[max(folds)]
    y, n = y[np.argsort(-p, kind="stable")], len(y)
    edges = [round(n * step * i) for i in range(16)]
    rows = [{"slice": f"{a / n:.0%}-{b / n:.0%}", "frauds": int(y[a:b].sum()), "honest": int((1 - y[a:b]).sum()),
             "honest_per_fraud": (1 - y[a:b]).sum() / max(y[a:b].sum(), 1)} for a, b in zip(edges, edges[1:])]
    return pd.DataFrame(rows)


def draw(t: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(1, len(t) + 1), t.honest_per_fraud)
    ax.set(xlabel="Riskiest applicants, in slices of 1%", ylabel="Honest customers stopped per fraud caught",
           title=f"Stopping more people gets more expensive (month {max(TEST_MONTHS)})")
    ax.set_xticks(range(1, len(t) + 1))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    dev, _ = split(load())
    folds = {m: scores(dev, m) for m in TEST_MONTHS}
    slices = next_slice(folds)
    parts = [("Cost per 1,000 applicants (unit: one honest customer stopped)", compare(folds)),
             ("Saving of the rule learned on last month (95% interval)", savings(folds)),
             ("The rule learned on month 4, used in month 5", consequences(folds)),
             ("Slice by slice (month 5)", slices)]
    REPORTS.mkdir(exist_ok=True)
    draw(slices, REPORTS / "slices.png")
    (REPORTS / "threshold.md").write_text("# A threshold based on the cost of mistakes\n\n" + "\n\n".join(
        f"## {title}\n\n{to_markdown(t)}" for title, t in parts) + "\n", encoding="utf-8")
    for title, t in parts:
        print(f"\n{title}\n{t.round(3).to_string(index=False)}")
    print(f"\nSaved: {REPORTS / 'threshold.md'} and slices.png")


if __name__ == "__main__":
    main()
