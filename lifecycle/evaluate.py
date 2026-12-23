"""
How we measure, in one place, so every model in the project is judged by the same rules.

Main number: the share of frauds caught (TPR) when 5% of honest applicants are stopped by mistake
(FPR = 5%). The dataset's authors use the same one. Accuracy would be useless here: with about 1%
fraud, a model that catches nothing is right 99% of the time.
"""
from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from lifecycle import schema as s

MAX_FPR = 0.05
FIRST_TEST_MONTH = 3  # the first folds would have too little history to learn from


def tpr_at_fpr(y, score, fpr: float = MAX_FPR) -> float:
    """
    Applicants with exactly the same score can't be told apart. If the 5% limit falls inside such a
    group, only a part of it is stopped. Reading between two points of the curve gives the share of
    frauds we would catch on average by picking that part at random.
    """
    x, t, _ = roc_curve(y, score)
    return float(np.interp(fpr, x, t))


def interval(y, score, runs: int = 200, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval: draw new sets of applicants from this month and measure again."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    fraud, honest = score[y == 1], score[y == 0]
    labels = np.r_[np.ones(len(fraud)), np.zeros(len(honest))]
    values = [tpr_at_fpr(labels, np.r_[rng.choice(fraud, len(fraud)), rng.choice(honest, len(honest))])
              for _ in range(runs)]
    return tuple(np.percentile(values, [2.5, 97.5]))


def interval_of_gain(y, old, new, runs: int = 200, seed: int = 0) -> tuple[float, float]:
    """
    95% interval for "new minus old". Both models are measured on the same drawn applicants: a hard
    draw hurts both, so it cancels out. Two separate intervals would hide small but steady gains.
    """
    y, old, new = np.asarray(y), np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    rng = np.random.default_rng(seed)
    fraud, honest = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    gains = []
    for _ in range(runs):
        i = np.r_[rng.choice(fraud, len(fraud)), rng.choice(honest, len(honest))]
        gains.append(tpr_at_fpr(y[i], new[i]) - tpr_at_fpr(y[i], old[i]))
    return tuple(np.percentile(gains, [2.5, 97.5]))


def rolling(dev: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """
    Walk forward in time: learn from all months before m, test on month m, then move one month on.
    Several test months show whether a result is stable; one month could be luck.
    """
    for m in range(FIRST_TEST_MONTH, max(s.DEV_MONTHS) + 1):
        yield m, dev[dev[s.TIME] < m], dev[dev[s.TIME] == m]


def score_row(name: str, month: int, y, score) -> dict:
    low, high = interval(y, score)
    return {"model": name, "month": month, "tpr_at_5fpr": tpr_at_fpr(y, score), "low": low, "high": high,
            "auc": roc_auc_score(y, score), "avg_precision": average_precision_score(y, score)}
