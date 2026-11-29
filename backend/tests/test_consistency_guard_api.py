"""The consistency guard through the HTTP surface, on the customers the model gets wrong.

Real scorer and queue artifact; the database transaction is rolled back (see test_api.py).
"""
import io
import json
from pathlib import Path

import pandas as pd
import pytest

from app.ml import worklist
from app.ml.scorer import example_customer
from tests.conftest import ensure_queued_customer
from tests.test_api import OFFICER_EMAIL, api_session, client  # noqa: F401  (fixtures)

CASES = json.loads((Path(__file__).parent / "fixtures" / "failure_cases.json").read_text())["cases"]
ACCOUNTS = [(case["pattern"], account, case) for case in CASES for account in case["accounts"]]
GUARD_FIELDS = {"model_band", "guard_flags", "needs_review"}


def late_customer():
    customer = example_customer()
    customer.update({f"PAY_{i}": 1 for i in range(1, 7)})
    return customer


def score(client, customer):
    return client.post("/predictions", json={"customer": customer, "scored_by": OFFICER_EMAIL})


def test_scoring_a_persistently_late_customer_raises_the_band(client):
    body = score(client, late_customer()).json()
    assert body["model_band"] == "Low" and body["risk_band"] == "Medium"
    assert body["needs_review"] and body["guard_flags"] == ["persistent_delay_floor"]


def test_scoring_a_normal_customer_is_untouched(client):
    body = score(client, example_customer()).json()
    assert body["risk_band"] == body["model_band"]
    assert body["guard_flags"] == [] and body["needs_review"] is False


def test_the_stored_prediction_holds_the_guarded_band(client):
    body = score(client, late_customer()).json()
    stored = client.get(f"/predictions/{body['prediction_id']}").json()
    assert stored["risk_band"] == "Medium"


def test_a_batch_marks_each_row_on_its_own(client):
    bad = example_customer()
    bad["PAY_1"] = 15
    frame = pd.DataFrame([example_customer(), late_customer(), bad])
    response = client.post(
        "/predictions/batch",
        files={"file": ("batch.csv", io.BytesIO(frame.to_csv(index=False).encode()), "text/csv")},
    )
    ok, late, invalid = response.json()["rows"]
    assert ok["needs_review"] is False and ok["guard_flags"] == []
    assert late["risk_band"] == "Medium" and late["model_band"] == "Low"
    assert invalid["needs_review"] and invalid["guard_flags"] == ["invalid_input"]


@pytest.mark.parametrize("pattern, account, case", ACCOUNTS, ids=lambda v: v if isinstance(v, str) else None)
def test_known_failures_through_the_officer_api(client, api_session, pattern, account, case):  # noqa: F811
    row = worklist.find(str(account))
    customer_id = ensure_queued_customer(api_session, row)

    queued = client.get(f"/officer/queue/{customer_id}").json()
    detail = client.get(f"/officer/customers/{customer_id}").json()
    for body in (queued, detail):
        assert body["risk_band"] == case["band"]
        assert body["needs_review"] == case["review"]
        assert GUARD_FIELDS <= body.keys()

    fresh = client.post(f"/officer/customers/{customer_id}/predict", params={"scored_by": OFFICER_EMAIL})
    assert fresh.status_code == 201
    assert fresh.json()["needs_review"] == case["review"]


def test_review_cases_can_be_found_in_the_queue_listing(client):
    page = client.get("/officer/queue", params={"limit": 500}).json()
    assert all(GUARD_FIELDS <= row.keys() for row in page["rows"])
    assert any(row["needs_review"] for row in worklist.all_rows())


def test_the_cardholder_view_never_carries_guard_fields():
    row = worklist.find("2657")
    view = worklist.cardholder_view({**row, "customer_id": "any"})
    assert not GUARD_FIELDS & view.keys()
