"""Loana's triage: request -> validated filter -> cohort, and "predict selected".

The filter and parsing checks need only the queue artifact. The API checks need an
ingested database, since a cohort can name any held-out customer.
"""
import json

import pytest

from app.ai import llm_client, triage_assistant
from app.ml import worklist
from app.schemas.worklist import TriageFilter
from tests.test_api import (  # noqa: F401  (fixture imports)
    OFFICER_EMAIL,
    api_session,
    client,
    riskiest_customer_id,
)


@pytest.fixture
def rows():
    rows = worklist.all_rows()
    if not rows:
        pytest.skip("no queue artifact; run: python -m app.ml.train")
    return rows


def _llm(text=None, failure=None):
    return llm_client.LlmCall(
        text=text, model="test-model", latency_ms=5, failure=failure,
        prompt_tokens=None, completion_tokens=None,
    )


def _ask(text="customers 3 months behind and getting worse"):
    return [{"role": "user", "content": text}]


def _where(column, op, value):
    return {"column": column, "op": op, "value": value}


BEHIND_AND_WORSE = {"conditions": [
    _where("months_in_arrears", "ge", 3), _where("trajectory", "eq", "deteriorating"),
]}


# --- the filter ---------------------------------------------------------------


def test_a_cohort_row_carries_no_score(rows):
    row = worklist.cohort_row(rows[0])
    assert not {"probability", "risk_band", "flagged", "reasons"} & row.keys()


def test_the_filter_selects_only_matching_customers(rows):
    chosen = worklist.select_cohort(rows, BEHIND_AND_WORSE)
    assert chosen
    assert all(r["months_in_arrears"] >= 3 and r["trajectory"] == "deteriorating" for r in chosen)


def test_a_range_either_and_an_ascending_sort(rows):
    chosen = worklist.select_cohort(rows, {
        "conditions": [_where("months_in_arrears", "ge", 2), _where("months_in_arrears", "le", 4)],
        "either": [_where("current_balance", "lt", 10_000), _where("utilisation_now", "ge", 0.9)],
        "sort_by": "current_balance", "descending": False,
    })
    assert chosen
    assert all(2 <= r["months_in_arrears"] <= 4 for r in chosen)
    assert all(r["current_balance"] < 10_000 or r["utilisation_now"] >= 0.9 for r in chosen)
    balances = [r["current_balance"] for r in chosen]
    assert balances == sorted(balances)


def test_names_are_matched_without_regard_to_case(rows):
    first, second = rows[0]["account_number"], rows[1]["account_number"]
    names = {first: "Sara Haddad", second: "Omar Fares"}
    chosen = worklist.select_cohort(
        rows, {"conditions": [_where("full_name", "starts_with", "s")]}, names=names
    )
    assert [r["account_number"] for r in chosen] == [first]


def test_not_scored_leaves_out_scored_accounts(rows):
    everyone = worklist.select_cohort(rows, {})
    first = everyone[0]["account_number"]
    unscored = worklist.select_cohort(
        rows, {"conditions": [_where("risk_band", "eq", None)]}, {first: "High"}
    )
    assert first not in {r["account_number"] for r in unscored}
    assert len(unscored) == len(everyone) - 1


def test_the_same_filter_lists_the_same_people_in_the_same_order(rows):
    criteria = {
        "conditions": [_where("months_with_no_payment", "ge", 3)], "sort_by": "current_balance",
    }
    assert worklist.select_cohort(rows, criteria) == worklist.select_cohort(rows, criteria)


def test_the_description_is_written_from_the_filter():
    text = worklist.describe_cohort({
        "conditions": [*BEHIND_AND_WORSE["conditions"], _where("risk_band", "eq", None)],
        "either": [_where("current_balance", "lt", 31_830), _where("utilisation_now", "ge", 0.9)],
        "sort_by": "full_name", "descending": False,
    })
    assert text == (
        "Customers with months behind at least 3, trend is deteriorating, not scored yet, "
        "balance under US$1,000 or limit used at least 90%, sorted by name, A to Z."
    )


# --- Loana's output -----------------------------------------------------------


def _answers(monkeypatch, criteria):
    sent = json.dumps({"filter": criteria})
    monkeypatch.setattr(llm_client, "chat", lambda m: _llm(sent))


def test_a_valid_filter_becomes_the_reply(monkeypatch):
    _answers(monkeypatch, BEHIND_AND_WORSE)

    turn = triage_assistant.interpret(_ask())

    assert (turn.source, turn.note) == ("model", "")
    assert [c.value for c in turn.filter.conditions] == [3, "deteriorating"]
    # The LLM's own words never reach the officer.
    assert turn.reply == worklist.describe_cohort(turn.filter.model_dump())


def test_six_months_unpaid_is_read_as_five(monkeypatch):
    _answers(monkeypatch, {"conditions": [_where("months_with_no_payment", "ge", 6)]})

    turn = triage_assistant.interpret(_ask("no payment in 6 months"))

    assert turn.filter.conditions[0].value == 5
    assert turn.note == ""


def test_amounts_are_asked_in_us_dollars_and_filtered_in_twd(monkeypatch):
    prompts = []
    sent = json.dumps({"filter": {
        "either": [_where("credit_limit", "le", 2000)], "limit": 9000,
    }})
    monkeypatch.setattr(llm_client, "chat", lambda m: prompts.append(m) or _llm(sent))

    turn = triage_assistant.interpret(
        _ask("limit under US$2,000"),
        TriageFilter(conditions=[_where("current_balance", "gt", 31_830)]),
    )

    assert turn.filter.either[0].value == pytest.approx(63_660)
    assert "credit limit at most US$2,000" in turn.reply
    # The model is shown the filter on screen in US$ too, and a huge count is capped.
    assert '"value": 1000' in prompts[0][0]["content"]
    assert turn.filter.limit == 500


def test_prose_around_the_json_is_ignored(monkeypatch):
    monkeypatch.setattr(
        llm_client, "chat",
        lambda m: _llm('Sure! 42 customers match: {"filter": {"limit": 3}}'),
    )
    turn = triage_assistant.interpret(_ask())
    assert turn.filter.limit == 3 and "42" not in turn.reply


@pytest.mark.parametrize(
    "text, reason",
    [
        ("I think you want the risky ones.", "triage_not_json"),
        ('{"customers": [1, 2]}', "triage_wrong_shape"),
        ('{"filter": {"probability": 0.9}}', "triage_invalid_filter"),
        (
            '{"filter": {"conditions": [{"column": "probability", "op": "ge", "value": 0.9}]}}',
            "triage_invalid_filter",
        ),
        (
            '{"filter": {"conditions": [{"column": "trajectory", "op": "eq", "value": "bad"}]}}',
            "triage_invalid_filter",
        ),
    ],
)
def test_anything_but_a_valid_filter_falls_back(monkeypatch, text, reason):
    monkeypatch.setattr(llm_client, "chat", lambda m: _llm(text))
    turn = triage_assistant.interpret(_ask())
    assert (turn.source, turn.filter, turn.failure) == ("template", None, reason)


def test_without_a_model_the_template_answers(monkeypatch):
    monkeypatch.setattr(llm_client, "chat", lambda m: _llm(failure="llm_unreachable"))
    turn = triage_assistant.interpret(_ask())
    assert turn.source == "template" and turn.note and turn.filter is None


def test_a_request_that_cannot_be_filtered_is_warned_about(monkeypatch):
    monkeypatch.setattr(llm_client, "chat", lambda m: _llm('{"filter": null}'))
    turn = triage_assistant.interpret(_ask("approve this loan"))
    assert (turn.source, turn.filter) == ("model", None)
    assert turn.note == triage_assistant.NOT_APPLIED


def test_the_officer_score_keeps_only_that_latest_band(rows):
    first, second = rows[0]["account_number"], rows[1]["account_number"]
    criteria = {"conditions": [_where("risk_band", "eq", "Low")]}
    chosen = worklist.select_cohort(rows, criteria, {first: "Low", second: "High"})
    assert [r["account_number"] for r in chosen] == [first]
    assert "officer score is Low" in worklist.describe_cohort(criteria)


# --- the briefing -------------------------------------------------------------


def test_the_briefing_counts_each_quick_cohort(rows):
    cohorts = worklist.briefing(rows, set())
    for cohort, (label, criteria) in zip(cohorts, worklist.QUICK_COHORTS):
        assert cohort["label"] == label
        assert cohort["total"] == len(worklist.select_cohort(rows, criteria))


def test_the_briefing_text_is_written_from_the_counts():
    text = worklist.describe_briefing([{"total": 14}, {"total": 0}, {"total": 40}])
    assert "**14** getting worse" in text and "**40** using 90%+" in text
    assert "no payment" not in text


def test_an_empty_briefing_says_nothing_is_flagged():
    text = worklist.describe_briefing([{"total": 0}] * 3)
    assert text.startswith("Nothing is flagged for review")


# --- the API ------------------------------------------------------------------


def _cohort_or_skip(response):
    if response.status_code == 503:
        pytest.skip("database not ingested; run: python -m app.db.ingest")
    assert response.status_code == 200, response.text
    return response.json()


def test_the_cohort_endpoint_pages_without_repeating_anyone(client):
    first = _cohort_or_skip(client.post("/officer/cohort", json={"limit": 5}))
    second = _cohort_or_skip(client.post("/officer/cohort?offset=5", json={"limit": 5}))
    ids = [row["customer_id"] for row in first["rows"] + second["rows"]]
    assert len(set(ids)) == 10 and first["total"] == second["total"]


def test_the_cohort_endpoint_respects_the_limit(client):
    body = _cohort_or_skip(
        client.post("/officer/cohort", json={"conditions": [_where("months_in_arrears", "ge", 2)], "limit": 5})
    )
    assert len(body["rows"]) <= 5 <= body["total"]
    assert all(r["months_in_arrears"] >= 2 for r in body["rows"])
    assert all("probability" not in r for r in body["rows"])


def test_the_briefing_endpoint_names_no_single_customer(client):
    body = _cohort_or_skip(client.get("/officer/briefing"))
    assert len(body["cohorts"]) == len(worklist.QUICK_COHORTS)
    assert "lead" not in body
    assert "probability" not in str(body)


def test_triage_turns_are_logged_with_the_officer(client, api_session, monkeypatch):
    from app.db.models import TriageTurn, User

    sent = {"filter": {"conditions": [_where("months_in_arrears", "ge", 2)], "limit": 3}}
    monkeypatch.setattr(llm_client, "chat", lambda m: _llm(json.dumps(sent)))
    officer = api_session.query(User).filter_by(email=OFFICER_EMAIL).one_or_none()
    if officer is None:
        pytest.skip("officer not seeded; run: python -m app.db.seed")

    body = _cohort_or_skip(client.post(
        "/officer/triage", json={"messages": _ask("2+ months behind"), "asked_by": OFFICER_EMAIL}
    ))

    logged = api_session.query(TriageTurn).order_by(TriageTurn.created_at.desc()).first()
    assert logged.user_message == "2+ months behind"
    assert logged.officer_id == officer.id
    assert logged.filter["conditions"][0]["value"] == 2
    assert logged.matched == body["cohort"]["total"]
    assert (logged.source, logged.llm_model) == ("model", "test-model")


def test_a_failed_triage_turn_is_logged_with_the_discarded_text(client, api_session, monkeypatch):
    from app.db.models import TriageTurn

    monkeypatch.setattr(llm_client, "chat", lambda m: _llm("not json at all"))
    response = client.post("/officer/triage", json={"messages": _ask("anything")})
    if response.status_code == 503:
        pytest.skip("database not available")

    logged = api_session.query(TriageTurn).order_by(TriageTurn.created_at.desc()).first()
    assert logged.source == "template" and logged.fallback_reason == "triage_not_json"
    assert logged.rejected_reply == "not json at all" and logged.officer_id is None


def test_the_briefing_is_built_once_a_day_and_rebuilt_when_stale(client, api_session):
    from datetime import date, timedelta

    from app.db.models import DailyBriefing

    first = _cohort_or_skip(client.get("/officer/briefing"))
    stored = api_session.get(DailyBriefing, date.today())
    assert stored is not None and stored.payload["text"] == first["text"]

    # Today's copy is served as stored, even if the counts have since moved.
    stored.payload = {**stored.payload, "text": "stored copy"}
    api_session.flush()
    assert client.get("/officer/briefing").json()["text"] == "stored copy"

    # A copy from yesterday is stale: today's request builds a new one.
    stored.day = date.today() - timedelta(days=1)
    api_session.flush()
    assert client.get("/officer/briefing").json()["text"] != "stored copy"


def test_the_cohort_endpoint_rejects_unknown_fields(client):
    assert client.post("/officer/cohort", json={"probability": 0.5}).status_code == 422


def test_triage_returns_a_cohort(client, monkeypatch):
    sent = {"filter": {"conditions": [_where("months_in_arrears", "ge", 2)], "limit": 3}}
    monkeypatch.setattr(llm_client, "chat", lambda m: _llm(json.dumps(sent)))

    body = _cohort_or_skip(client.post("/officer/triage", json={"messages": _ask()}))

    assert body["source"] == "model"
    assert len(body["cohort"]["rows"]) <= 3


def test_predict_selected_stores_one_score_each(client, riskiest_customer_id):
    response = client.post(
        "/officer/predictions",
        json={"customer_ids": [riskiest_customer_id], "scored_by": OFFICER_EMAIL},
    )
    assert response.status_code == 201
    [score] = response.json()
    assert score["risk_band"] in worklist.BANDS and score["prediction_id"]


def test_predict_selected_is_capped_at_ten(client, riskiest_customer_id):
    response = client.post(
        "/officer/predictions",
        json={"customer_ids": [riskiest_customer_id] * 11, "scored_by": OFFICER_EMAIL},
    )
    assert response.status_code == 422


def test_predict_selected_needs_a_known_officer(client, riskiest_customer_id):
    response = client.post(
        "/officer/predictions",
        json={"customer_ids": [riskiest_customer_id], "scored_by": "nobody@example.com"},
    )
    assert response.status_code in (403, 404)


def test_a_live_row_matches_the_precomputed_queue_row():
    queued = worklist.all_rows()[0]
    record = {"LIMIT_BAL": queued["credit_limit"]}
    for month in queued["history"]:
        position = month["month"]
        record[f"PAY_{position}"] = month["payment_status"]
        record[f"BILL_AMT{position}"] = month["bill_amount"]
        record[f"PAY_AMT{position}"] = month["amount_paid"]

    live = worklist.live_row("live-check", record)

    assert live["account_number"] == "live-check"
    assert abs(live["probability"] - queued["probability"]) < 1e-6
    assert live["risk_band"] == queued["risk_band"]
    assert [r["feature"] for r in live["reasons"]] == [r["feature"] for r in queued["reasons"]]


def test_the_filter_on_screen_is_part_of_the_prompt(monkeypatch):
    prompts = []

    def chat(messages):
        prompts.append(messages[0]["content"])
        return _llm()

    monkeypatch.setattr(llm_client, "chat", chat)
    triage_assistant.interpret(_ask(), TriageFilter(conditions=[_where("trajectory", "eq", "deteriorating")]))
    triage_assistant.interpret(_ask(), TriageFilter())

    assert '"value": "deteriorating"' in prompts[0]
    assert prompts[1] == triage_assistant.SYSTEM_PROMPT
