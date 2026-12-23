"""
After the final exam: why did retraining not save anything on months 6 and 7?

    python -m lifecycle.after_exam

This was written after the result was known. It explains the result, it is not a second exam: a better
rule found here would have to prove itself on months that nobody has seen yet.
"""
import numpy as np
import pandas as pd

from lifecycle import schema as s
from lifecycle.aging import Models
from lifecycle.data import load
from lifecycle.explore import REPORTS, to_markdown
from lifecycle.fairness import RATIO
from lifecycle.final_exam import FIXED_SHARE, RESULT, known_months
from lifecycle.threshold import break_even, cost, saving


def two_by_two(models: Models, months: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two models (old, retrained) times two ways to decide (by probability, by share)."""
    y = np.concatenate([models.answers(m) for m in months])
    scores = {"never retrained": [models.score((0,), m) for m in months],
              "retrained": [models.score(known_months(m), m) for m in months]}
    decide = {"by probability": lambda p: p > break_even(RATIO), "riskiest 5%": lambda p: p > np.quantile(p, 1 - FIXED_SHARE)}
    stops = {(a, b): np.concatenate([rule(p) for p in ps]) for a, ps in scores.items() for b, rule in decide.items()}
    table = pd.DataFrame([{"model": a, "decision": b, "stopped": int(x.sum()), "frauds_caught": int(y[x].sum()),
                           "expected_by_real": sum(p.sum() for p in scores[a]) / y.sum(),
                           "cost_per_1000": cost(y, x, RATIO)} for (a, b), x in stops.items()])
    rows = []
    for b in decide:
        gain, low, high = saving(y, stops["never retrained", b], stops["retrained", b], RATIO)
        rows.append({"question": f"does retraining pay, deciding {b}?", "saving": gain, "low": low, "high": high})
    for a in scores:
        gain, low, high = saving(y, stops[a, "by probability"], stops[a, "riskiest 5%"], RATIO)
        rows.append({"question": f"does deciding by share pay, model {a}?", "saving": gain, "low": low, "high": high})
    return table, pd.DataFrame(rows)


def main() -> None:
    if not RESULT.exists():
        raise SystemExit("Take the exam first: python -m lifecycle.final_exam")
    table, answers = two_by_two(Models(load()), tuple(s.TEST_MONTHS))
    parts = [("Two models, two ways to decide (months 6 and 7)", table), ("What makes the difference?", answers)]
    (REPORTS / "after_exam.md").write_text("# After the exam: why did retraining not pay?\n\nWritten after the result was "
        "known. An explanation, not a second exam.\n\n" + "\n\n".join(f"## {t}\n\n{to_markdown(x)}" for t, x in parts)
        + "\n", encoding="utf-8")
    for title, t in parts:
        print(f"\n{title}\n{t.round(4).to_string(index=False)}")
    print(f"\nSaved: {REPORTS / 'after_exam.md'}")


if __name__ == "__main__":
    main()
