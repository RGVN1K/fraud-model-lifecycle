"""
Step 2: get to know the data before any model.

    python -m lifecycle.explore

Everything that uses the fraud label looks at the development months only. If we studied the test
months now, we would choose ideas that suit them, and the final score would no longer be honest.

Writes reports/explore.md and reports/months.png. Only totals are saved, never rows: the license does
not allow sharing the data.
"""
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lifecycle import schema as s
from lifecycle.data import ROOT, load, split

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

REPORTS = ROOT / "reports"


def by_month(dev: pd.DataFrame) -> pd.DataFrame:
    """Fraud rate per month with a 95% interval: is a change real, or just few fraud cases?"""
    t = dev.groupby(s.TIME)[s.TARGET].agg(applications="size", frauds="sum")
    t["fraud_rate"] = t.frauds / t.applications
    half = 1.96 * np.sqrt(t.fraud_rate * (1 - t.fraud_rate) / t.applications)
    t["low"], t["high"] = t.fraud_rate - half, t.fraud_rate + half
    return t.reset_index()


def missing(dev: pd.DataFrame) -> pd.DataFrame:
    """Is "unknown" itself a signal? Compare the fraud rate where a value is missing and where it isn't."""
    rows = []
    for col in s.NEGATIVE_MEANS_MISSING:
        gone = dev[col].isna()
        rows.append({"column": col, "missing_share": gone.mean(),
                     "fraud_if_missing": dev.loc[gone, s.TARGET].mean() if gone.any() else np.nan,
                     "fraud_if_known": dev.loc[~gone, s.TARGET].mean() if (~gone).any() else np.nan})
    return pd.DataFrame(rows).sort_values("missing_share", ascending=False, ignore_index=True)


def as_number(dev: pd.DataFrame, col: str) -> pd.Series:
    """
    A category gets the fraud rate of its group, so it can be ranked like a number. This looks at the
    label, which is slightly too kind to the column; fine for a first ranking, never for a model score.
    """
    if col in s.CATEGORICAL:
        return dev[col].map(dev.groupby(col, observed=True)[s.TARGET].mean()).astype(float)
    return dev[col].astype(float)


def single_feature_auc(dev: pd.DataFrame) -> pd.DataFrame:
    """
    How well does one column alone sort fraud above honest applications? 0.5 = not at all, 1 = perfectly.
    Below 0.5 means "the lower, the more fraud", which is just as useful, so we flip it.
    A single column close to 1 would be a warning: it probably knows the answer (leakage).
    """
    rows = []
    for col in s.FEATURES:
        x = as_number(dev, col)
        known = x.notna()
        if x[known].nunique() < 2:
            rows.append({"column": col, "auc": 0.5, "direction": "constant"})
            continue
        auc = roc_auc_score(dev.loc[known, s.TARGET], x[known])
        rows.append({"column": col, "auc": max(auc, 1 - auc),
                     "direction": "category" if col in s.CATEGORICAL else "higher = more fraud" if auc >= 0.5
                     else "lower = more fraud"})
    return pd.DataFrame(rows).sort_values("auc", ascending=False, ignore_index=True)


def psi(before: pd.Series, after: pd.Series, bins: int = 10) -> float:
    """
    Population Stability Index: how different are two groups of values? 0 = the same.
    Cut `before` into ten equally full bins, then compare the share of rows per bin.
    A usual rule of thumb: below 0.1 little change, above 0.25 a lot. It is a convention, not a law.
    Unknown values get a bin of their own, because "more unknowns than before" is also a change.
    """
    if isinstance(before.dtype, pd.CategoricalDtype):
        p, q = (x.astype(str).value_counts(normalize=True) for x in (before, after))
        labels = p.index.union(q.index)
        p, q = p.reindex(labels, fill_value=0).to_numpy(), q.reindex(labels, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.nanquantile(before.astype(float), np.linspace(0, 1, bins + 1)[1:-1]))

        def shares(x):
            x = x.astype(float).to_numpy()
            place = np.where(np.isnan(x), len(edges) + 1, np.searchsorted(edges, x, side="left"))
            return np.bincount(place, minlength=len(edges) + 2) / len(x)
        p, q = shares(before), shares(after)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)  # an empty bin would give log(0)
    return float(((q - p) * np.log(q / p)).sum())


def drift(dev: pd.DataFrame) -> pd.DataFrame:
    """Which columns change most between the first and the last development month?"""
    first, last = dev[dev[s.TIME] == min(s.DEV_MONTHS)], dev[dev[s.TIME] == max(s.DEV_MONTHS)]
    rows = [{"column": c, "psi": psi(first[c], last[c])} for c in s.FEATURES]
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def draw_months(t: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(t[s.TIME], t.fraud_rate * 100, yerr=(t.high - t.fraud_rate) * 100, marker="o", capsize=4)
    ax.set(xlabel="Month", ylabel="Fraud rate (%)", title="Fraud rate per month (bars: 95% interval)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def to_markdown(t: pd.DataFrame) -> str:
    def cell(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in row) + " |" for row in t.itertuples(index=False)])


def main() -> None:
    dev, _ = split(load())
    REPORTS.mkdir(exist_ok=True)
    months = by_month(dev)
    draw_months(months, REPORTS / "months.png")
    parts = [("Fraud rate per month", months), ("Missing values", missing(dev)),
             ("Each column alone", single_feature_auc(dev)), ("Change from month 0 to month 5 (PSI)", drift(dev))]
    text = "# Exploration (development months 0-5 only)\n\n" + "\n\n".join(
        f"## {title}\n\n{to_markdown(t)}" for title, t in parts) + "\n"
    (REPORTS / "explore.md").write_text(text, encoding="utf-8")
    for title, t in parts:
        print(f"\n{title}\n{t.to_string(index=False)}")
    print(f"\nSaved: {REPORTS / 'explore.md'} and months.png")


if __name__ == "__main__":
    main()
