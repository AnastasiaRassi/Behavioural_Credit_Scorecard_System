"""The officer's "predict default" action, and what each role then sees.

The point of these checks is that the officer and the cardholder end up looking
at the same prediction, while still being sent different payloads.
"""
import uuid

import pytest

from app.ml import worklist
from tests.conftest import bearer
from tests.test_api import (  # noqa: F401  (fixture imports)
    OFFICER_EMAIL,
    api_session,
    client,
    riskiest_customer_id,
)


@pytest.fixture
def customer_id(riskiest_customer_id) -> str:
    return riskiest_customer_id


def _predict(client, customer_id: str, officer: str = OFFICER_EMAIL):
    return client.post(
        f"/officer/customers/{customer_id}/predict", params={"scored_by": officer}
    )


def _cardholder_view(client, customer_id: str):
    """Read as the officer: these cases are about the payload, not the boundary."""
    return client.get(f"/cardholders/{customer_id}", headers=bearer(OFFICER_EMAIL))


def test_an_officer_can_run_a_prediction(client, customer_id):
    response = _predict(client, customer_id)
    assert response.status_code == 201

    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_band"] in {"Low", "Medium", "High"}
    assert body["flagged"] == (body["probability"] >= body["threshold"])
    assert body["model_version"]


def test_the_prediction_comes_with_its_explanation(client, customer_id):
    body = _predict(client, customer_id).json()

    assert body["reasons"], "a prediction with no reasons is not explainable"
    assert all(reason["description"] for reason in body["reasons"])
    assert all("raises_risk" in reason for reason in body["reasons"])


def test_a_fresh_prediction_agrees_with_the_queue(client, customer_id):
    """Scoring blind reaches the same number the overnight queue recorded."""
    queued = client.get(f"/officer/customers/{customer_id}").json()
    fresh = _predict(client, customer_id).json()

    assert fresh["probability"] == pytest.approx(queued["probability"], abs=1e-4)
    assert fresh["risk_band"] == queued["risk_band"]


def test_the_prediction_is_stored_and_readable(client, customer_id):
    created = _predict(client, customer_id).json()
    stored = client.get(f"/predictions/{created['prediction_id']}").json()

    assert stored["probability"] == pytest.approx(created["probability"])
    assert stored["explanation"]["reasons"]

def test_the_officer_who_ran_the_prediction_is_recorded(client, customer_id, api_session):
    from app.db.models import Prediction, User

    created = _predict(client, customer_id).json()

    stored = api_session.get(Prediction, uuid.UUID(created["prediction_id"]))
    officer = api_session.query(User).filter_by(email=OFFICER_EMAIL).one()
    assert stored.scored_by_user_id == officer.id


def test_the_detail_page_reports_the_latest_prediction(client, customer_id):
    assert client.get(f"/officer/customers/{customer_id}").json()[
        "latest_prediction"
    ] is None

    created = _predict(client, customer_id).json()
    latest = client.get(f"/officer/customers/{customer_id}").json()["latest_prediction"]

    assert latest is not None
    assert latest["id"] == created["prediction_id"]


def test_running_it_twice_keeps_both_scores(client, customer_id):
    first = _predict(client, customer_id).json()
    second = _predict(client, customer_id).json()

    assert first["prediction_id"] != second["prediction_id"]
    latest = client.get(f"/officer/customers/{customer_id}").json()["latest_prediction"]
    assert latest["id"] == second["prediction_id"]


def test_the_cardholder_sees_the_officer_prediction(client, customer_id):
    _predict(client, customer_id)
    cardholder = _cardholder_view(client, customer_id).json()
    officer_view = client.get(f"/officer/customers/{customer_id}").json()

    assert cardholder["risk_band"] == officer_view["latest_prediction"]["risk_band"]
    assert cardholder["needs_attention"] == officer_view["latest_prediction"]["flagged"]
    assert cardholder["reasons"]


def test_the_cardholder_still_is_not_sent_the_number(client, customer_id):
    _predict(client, customer_id)
    body = _cardholder_view(client, customer_id).json()

    assert "probability" not in body
    assert "threshold" not in body
    assert all("effect" not in reason for reason in body["reasons"])


def test_a_decision_attaches_to_the_prediction_that_was_run(client, customer_id):
    created = _predict(client, customer_id).json()
    decision = client.post(
        f"/officer/customers/{customer_id}/decisions",
        json={
            "action": "contact_customer",
            "justification": "Score run today; calling the customer.",
            "decided_by": OFFICER_EMAIL,
        },
    ).json()

    assert decision["prediction_id"] == created["prediction_id"]


def test_predicting_needs_a_known_officer(client, customer_id):
    assert _predict(client, customer_id, "nobody@example.test").status_code == 404


def test_predicting_an_unknown_customer_is_a_404(client):
    assert _predict(client, "C-nobody").status_code == 404
    assert _predict(client, str(uuid.uuid4())).status_code == 404


def test_the_stored_input_withholds_protected_attributes(client, customer_id):
    created = _predict(client, customer_id).json()
    stored = client.get(f"/predictions/{created['prediction_id']}").json()

    # The read payload does not expose raw_input, so check the record directly.
    from app.db.queue_predictions import raw_input_from_history

    raw = raw_input_from_history(worklist.all_rows()[0])
    for protected in ("SEX", "AGE", "EDUCATION", "MARRIAGE"):
        assert protected not in raw
    assert raw["_protected_attributes_withheld"] is True
    assert stored["risk_band"] in {"Low", "Medium", "High"}


@pytest.fixture
def unpredicted_customer_id(api_session) -> str:
    """A customer outside the precomputed queue with no stored prediction."""
    from sqlalchemy import select

    from app.db.models import Customer, Prediction

    queued = {row["account_number"] for row in worklist.all_rows()}
    predicted = select(Prediction.subject_customer_id)
    for customer in api_session.scalars(
        select(Customer).where(Customer.id.not_in(predicted)).limit(200)
    ):
        if customer.account_number not in queued and not customer.account_number.startswith("W-"):
            return str(customer.id)
    pytest.skip("no unpredicted customer outside the queue")


def test_a_cardholder_sees_no_model_output_until_they_ask(client, unpredicted_customer_id):
    before = _cardholder_view(client, unpredicted_customer_id)
    assert before.status_code == 200
    body = before.json()
    assert body["predicted"] is False
    assert body["risk_band"] is None and body["reasons"] == [] and body["coaching"] is None
    assert len(body["history"]) == 6

    asked = client.post(
        f"/cardholders/{unpredicted_customer_id}/prediction", headers=bearer(OFFICER_EMAIL)
    )
    assert asked.status_code == 201
    assert asked.json()["predicted"] is True
    assert asked.json()["risk_band"] in {"Low", "Medium", "High"}

    # Stored, so the next read shows it without asking again.
    assert _cardholder_view(client, unpredicted_customer_id).json()["predicted"] is True


def test_asking_loana_stores_no_prediction(client, unpredicted_customer_id):
    response = client.post(
        f"/cardholders/{unpredicted_customer_id}/chat",
        json={"messages": [{"role": "user", "content": "Why am I at risk?"}]},
        headers=bearer(OFFICER_EMAIL),
    )

    assert response.status_code == 200
    assert _cardholder_view(client, unpredicted_customer_id).json()["predicted"] is False


def test_the_reset_empties_one_customer_and_what_hangs_off_the_score(
    client, customer_id, api_session
):
    from app.db import reset_predictions
    from app.db.models import Customer

    account = api_session.get(Customer, uuid.UUID(customer_id)).account_number
    _predict(client, customer_id)
    client.post(
        f"/officer/customers/{customer_id}/decisions",
        json={"decided_by": OFFICER_EMAIL, "action": "monitor", "justification": "Watch."},
    )
    before = reset_predictions.count(api_session, [account])
    assert before["predictions"] >= 1 and before["decisions"] >= 1
    everyone = reset_predictions.count(api_session, [])["predictions"]

    # The test's transaction is rolled back, so nothing is really deleted.
    reset_predictions.clear(api_session, [account])

    assert not any(reset_predictions.count(api_session, [account]).values())
    assert reset_predictions.count(api_session, [])["predictions"] == everyone - before["predictions"]
    assert client.get(f"/officer/customers/{customer_id}").json()["latest_prediction"] is None
