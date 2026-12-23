"""
Step 9b: the model as a web service. Another program sends one application and gets a decision back.

    uvicorn api:app      then open http://127.0.0.1:8000/docs

What the earlier steps decided is built in:
- The answer is "review", never "refuse": most people above the limit are honest (steps 3 and 5).
- The number is called a score, not a probability, because its meaning moves from month to month (step 7).
- The customer's age is not accepted (step 6).
- The strongest reasons are returned, so that the employee knows where to look (step 6).
- The service watches its own share of reviews, the alarm that worked best without answers (step 8).
"""
import json
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import lightgbm
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from lifecycle import schema as s
from lifecycle.release import FOLDER

CHANGE_LIMIT = 0.25    # the same limit as in step 8
MIN_APPLICATIONS = 2000  # below this, the share jumps around by chance

Number = Annotated[float, Field(allow_inf_nan=False)]
Known = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Flag = Literal[0, 1]


class Application(BaseModel):
    """One application. Unknown values are sent as null, not as -1: the model treats "unknown" as information."""
    model_config = ConfigDict(extra="forbid")

    income: Annotated[float, Field(ge=0, le=1, description="Income as a share of the highest group, 0.1 to 0.9")]
    name_email_similarity: Annotated[float, Field(ge=0, le=1)]
    prev_address_months_count: Known | None
    current_address_months_count: Known | None
    days_since_request: Known
    intended_balcon_amount: Known | None
    zip_count_4w: Known
    bank_branch_count_8w: Known
    date_of_birth_distinct_emails_4w: Known
    credit_risk_score: Number
    bank_months_count: Known | None
    proposed_credit_limit: Known
    session_length_in_minutes: Known | None
    device_distinct_emails_8w: Known | None
    email_is_free: Flag
    phone_home_valid: Flag
    phone_mobile_valid: Flag
    has_other_cards: Flag
    foreign_request: Flag
    keep_alive_session: Flag
    payment_type: str
    employment_status: str
    housing_status: str
    source: str
    device_os: str


class Reason(BaseModel):
    column: str
    value: float | str | None
    push: float


class Decision(BaseModel):
    decision: Literal["accept", "review"]
    score: float
    limit: float
    reasons: list[Reason]
    unknown_categories: list[str]


class Service:
    def __init__(self, folder=FOLDER):
        self.info = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        self.model = lightgbm.Booster(model_file=str(folder / "model.txt"))
        self.lock, self.seen, self.reviewed = threading.Lock(), 0, 0

    def row(self, application: Application) -> pd.DataFrame:
        """The same types as in training. A category the model has never seen becomes "unknown"."""
        values = application.model_dump()
        row = pd.DataFrame([[values[c] for c in self.info["columns"]]], columns=self.info["columns"])
        for c in row.columns:
            if c in s.CATEGORICAL:
                known = self.info["categories"][c]
                row[c] = pd.Categorical([values[c] if values[c] in known else None], known)
            else:
                row[c] = row[c].astype(float)
        return row

    def decide(self, application: Application, top: int = 3) -> Decision:
        row, sent = self.row(application), application.model_dump()
        score = float(self.model.predict(row)[0])
        push = pd.Series(np.asarray(self.model.predict(row, pred_contrib=True))[0, :-1], index=row.columns)
        push = push[push > 0].sort_values(ascending=False).head(top)
        review = score > self.info["limit"]
        with self.lock:
            self.seen, self.reviewed = self.seen + 1, self.reviewed + review
        return Decision(decision="review" if review else "accept", score=score, limit=self.info["limit"],
                        reasons=[Reason(column=c, value=sent[c], push=round(float(v), 3)) for c, v in push.items()],
                        unknown_categories=[c for c in s.CATEGORICAL if row[c].isna().iloc[0]])

    def monitoring(self) -> dict:
        with self.lock:
            seen, reviewed = self.seen, self.reviewed
        share, usual = reviewed / seen if seen else None, self.info["review_share"]
        enough = seen >= MIN_APPLICATIONS
        return {"applications": seen, "review_share": share, "expected_share": usual,
                "alarm": abs(share / usual - 1) > CHANGE_LIMIT if enough else None,
                "note": "" if enough else f"The alarm needs at least {MIN_APPLICATIONS} applications."}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (FOLDER / "model.txt").exists():
        raise RuntimeError("There is no model yet. Run: python -m lifecycle.release")
    app.state.service = Service()
    yield


app = FastAPI(title="Fraud model lifecycle", lifespan=lifespan,
              description="A learning project on synthetic data. Not for decisions about real people.")


def get_service(request: Request) -> Service:
    return request.app.state.service


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model")
def model(service: Service = Depends(get_service)) -> dict:
    return {k: v for k, v in service.info.items() if k != "categories"}


@app.post("/decide")
def decide(application: Application, service: Service = Depends(get_service)) -> Decision:
    return service.decide(application)


@app.get("/monitoring")
def monitoring(service: Service = Depends(get_service)) -> dict:
    return service.monitoring()
