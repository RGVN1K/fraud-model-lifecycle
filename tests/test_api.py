"""The service, with a small model trained on random data."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from lifecycle import schema as s
from lifecycle.aging import LIVE_COLUMNS
from lifecycle.boosting import fit, predict
from lifecycle.data import clean
from lifecycle.release import release

SMALL = {"n_estimators": 20, "num_leaves": 4, "min_child_samples": 20}


@pytest.fixture
def data(raw):
    raw["income"] = np.where(raw[s.TARGET] == 1, 0.9, 0.3)  # a signal we planted ourselves
    raw["name_email_similarity"] /= 50
    return clean(raw)


@pytest.fixture
def service(data, tmp_path):
    release(data, tmp_path, SMALL)
    return api.Service(tmp_path)


@pytest.fixture
def client(service):
    api.app.dependency_overrides[api.get_service] = lambda: service
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def as_json(row) -> dict:
    return {c: None if row[c] != row[c] else row[c] if isinstance(row[c], str) else float(row[c]) if c in s.NUMERIC
            else int(row[c]) for c in LIVE_COLUMNS}


def test_form_asks_for_exactly_the_columns_of_the_model():
    assert set(api.Application.model_fields) == set(LIVE_COLUMNS)


def test_service_gives_the_same_score_as_the_training_code(client, data):
    """The classic mistake: a value is prepared differently in the service than in training."""
    model = fit(data[data[s.TIME] <= 6], SMALL, LIVE_COLUMNS)
    sample = data[data[s.TIME] == 7].head(40)
    assert sample[s.NEGATIVE_MEANS_MISSING].isna().any().any()
    answers = [client.post("/decide", json=as_json(row)).json()["score"] for _, row in sample.iterrows()]
    assert answers == pytest.approx(list(predict(model, sample)), abs=1e-9)


def test_suspicious_application_goes_to_review_with_its_reason(client, data):
    fraud, honest = (as_json(data[data[s.TARGET] == y].iloc[0]) for y in (1, 0))
    answer = client.post("/decide", json=fraud).json()
    assert answer["decision"] == "review" and answer["score"] > answer["limit"]
    assert answer["reasons"][0]["column"] == "income" and answer["reasons"][0]["value"] == 0.9
    assert client.post("/decide", json=honest).json()["decision"] == "accept"


def test_new_category_is_answered_and_reported(client, data):
    body = as_json(data.iloc[0]) | {"device_os": "a system from the future"}
    answer = client.post("/decide", json=body)
    assert answer.status_code == 200 and answer.json()["unknown_categories"] == ["device_os"]


@pytest.mark.parametrize("change", [{"customer_age": 60}, {"bank_months_count": -1}, {"email_is_free": 2},
                                    {"income": "a lot"}])
def test_wrong_input_is_refused(client, data, change):
    assert client.post("/decide", json=as_json(data.iloc[0]) | change).status_code == 422


def test_missing_field_is_refused_instead_of_guessed(client, data):
    body = as_json(data.iloc[0])
    del body["credit_risk_score"]
    assert client.post("/decide", json=body).status_code == 422


@pytest.mark.parametrize("seen, reviewed, alarm", [(100, 50, None), (2000, 100, False), (2000, 150, True), (2000, 0, True)])
def test_alarm(service, seen, reviewed, alarm):
    service.seen, service.reviewed = seen, reviewed
    assert service.monitoring()["alarm"] is alarm
