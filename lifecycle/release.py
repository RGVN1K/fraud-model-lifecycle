"""
Step 9a: train the model that goes live and save it together with everything needed to use it.

    python -m lifecycle.release

It stands at the end of month 7. Answers arrive one month late, so the model learns from months 0-6. The
applications of month 7 are known without their answers, and that is enough to set the limit: the score
above which its riskiest 5% lie. This is the lesson of the final exam: a new model needs a new limit.

The model is saved as text (LightGBM's own format), not as a pickle: loading a pickle can run any code
that somebody hid in it. The folder stays out of Git, because the model was learned from licensed data.
"""
import json
from datetime import date

import lightgbm
import numpy as np
import pandas as pd

from lifecycle import schema as s
from lifecycle.aging import DELAY, LIVE_COLUMNS
from lifecycle.boosting import fit, predict
from lifecycle.data import ROOT, load
from lifecycle.final_exam import FIXED_SHARE

FOLDER = ROOT / "models"


def release(data: pd.DataFrame, folder=FOLDER, params: dict | None = None) -> dict:
    newest = int(data[s.TIME].max())
    train, latest = data[data[s.TIME] <= newest - DELAY], data[data[s.TIME] == newest]
    model = fit(train, params, LIVE_COLUMNS)
    info = {"created": date.today().isoformat(), "trained_on_months": [int(m) for m in sorted(train[s.TIME].unique())],
            "applications": len(train), "limit": float(np.quantile(predict(model, latest), 1 - FIXED_SHARE)),
            "limit_from_month": newest, "review_share": FIXED_SHARE, "columns": LIVE_COLUMNS,
            "categories": {c: list(data[c].cat.categories) for c in s.CATEGORICAL}, "lightgbm": lightgbm.__version__}
    folder.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(folder / "model.txt")
    (folder / "model.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    info = release(load())
    print(f"trained on months {info['trained_on_months']}, {info['applications']:,} applications")
    print(f"limit {info['limit']:.4f}: the riskiest {info['review_share']:.0%} of month {info['limit_from_month']}")
    print(f"saved: {FOLDER}")


if __name__ == "__main__":
    main()
