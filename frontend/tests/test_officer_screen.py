"""The officer screen end to end, with the API faked out."""
from datetime import datetime, timedelta, timezone

import pytest
from streamlit.testing.v1 import AppTest

import api

TIMEOUT = 30
NOW = datetime.now(timezone.utc)

# A customer is addressed by UUID and shown by account number. The ids here are
# stand-ins so a test cannot mix the two up.
NAMES = {"id-111": "Maya Haddad", "id-222": "Omar Fares"}
ACCOUNTS = {"id-111": "111", "id-222": "222"}


def _history() -> list[dict]:
    return [
        {
            "month": number, "label": f"Month {number}", "payment_status": 1,
            "payment_status_reading": "1 month late", "bill_amount": 1000.0,
            "amount_paid": 100.0, "utilisation": 0.8,
        }
        for number in range(1, 7)
    ]


def _detail(customer_id: str) -> dict:
    return {
        "customer_id": customer_id, "account_number": ACCOUNTS[customer_id],
        "full_name": NAMES[customer_id],
        "risk_band": "High", "probability": 0.7, "flagged": True,
        "credit_limit": 5000.0, "current_balance": 4000.0, "last_payment": 100.0,
        "months_in_arrears": 6, "segment": {"label": 1, "name": "Stretched"},
        "history": _history(), "latest_prediction": None,
        "highlights": {
            "utilisation_now": 0.8, "utilisation_mean": 0.8,
            "trajectory": "steady", "months_since_full_payment": None,
            "months_with_no_payment": 0,
        },
        "reasons": [
            {"feature": "PAY_1", "effect": 0.6, "description": "Last month was late"}
        ],
    }


def _scored() -> dict:
    return {
        "probability": 0.7, "risk_band": "High", "flagged": True, "threshold": 0.4,
        "reasons": [
            {"feature": "PAY_1", "description": "Last month was late", "raises_risk": True},
            {"feature": "PAY_AMT1", "description": "Paid a lot", "raises_risk": False},
        ],
    }


def _requests() -> list[dict]:
    return [
        {
            "request_id": "r1", "customer_id": "id-111", "account_number": "111",
            "full_name": "Maya Haddad",
            "requested_at": (NOW - timedelta(days=3)).isoformat(),
            "reason": "I paid in full last month.", "status": "pending",
        },
    ]


def _cohort(criteria: dict, offset: int = 0) -> dict:
    return {
        "description": "Customers with 2+ months in arrears, most months in arrears first.",
        "total": 41,
        "rows": [
            {
                "customer_id": "id-222", "account_number": "222", "full_name": "Omar Fares",
                "credit_limit": 5000.0, "current_balance": 4000.0, "last_payment": 0.0,
                "months_in_arrears": 4, "utilisation_now": 0.8,
                "trajectory": "deteriorating", "months_with_no_payment": 3,
                "last_risk_band": None, "last_scored_at": None,
            }
        ],
    }


def _briefing() -> dict:
    return {
        "text": "Flagged for review, no officer score yet: **41** getting worse and 2+ months behind.",
        "cohorts": [
            {"label": "Getting worse, 2+ months behind",
             "filter": {"conditions": [
                 {"column": "months_in_arrears", "op": "ge", "value": 2},
                 {"column": "trajectory", "op": "eq", "value": "deteriorating"},
             ]},
             "total": 41},
            {"label": "No payment in 3+ months",
             "filter": {"conditions": [{"column": "months_with_no_payment", "op": "ge", "value": 3}]},
             "total": 0},
        ],
    }


@pytest.fixture
def faked_api(monkeypatch):
    """Every call the screen makes, answered locally. Returns the decisions recorded."""
    class Recorded(list):
        rejected: list = []

    recorded = Recorded()
    rejected = recorded.rejected = []

    def decisions(customer_id):
        return []

    decisions.clear = lambda: None
    # What the API has stored, by customer: emptying it is the reset script.
    stored = recorded.stored = {}

    def predict(customer_id, scored_by):
        score = {**_scored(), "prediction_id": f"p-{customer_id}"}
        stored[customer_id] = {
            **score, "id": score["prediction_id"],
            "explanation": {"reasons": score["reasons"]},
        }
        return score

    def customer_detail(customer_id):
        return {**_detail(customer_id), "latest_prediction": stored.get(customer_id)}

    customer_detail.clear = lambda: None

    fakes = {
        "review_requests": lambda: _requests(),
        "customer_detail": customer_detail,
        "recourse": lambda customer_id, token: {
            "customer_id": customer_id, "current_band": "High",
            "target_band": "Medium", "reachable": True, "achieved_band": "Medium",
            "steps": [{"description": "Pay 500 this month"}], "note": "Reachable.",
        },
        "search_customers": lambda q, limit=10: [
            {
                "customer_id": f"id-{q}", "account_number": q,
                "full_name": NAMES[f"id-{q}"], "known": False,
            }
        ],
        "users": lambda role=None: [],
        "cohort": _cohort,
        "briefing": lambda: _briefing(),
        "triage": lambda messages, asked_by=None, current_filter=None: {
            "reply": "Customers with 2+ months in arrears, most months in arrears first.",
            "source": "model", "note": "",
            "filter": {"limit": 5}, "cohort": _cohort({}),
        },
        "decisions": decisions,
        "thread": lambda customer_id: [
            {
                "id": "r1", "kind": "message",
                "at": (NOW - timedelta(days=3)).isoformat(), "author": "Maya Haddad",
                "body": "I paid in full last month.", "action": None, "status": "pending",
            }
        ] if customer_id == "id-111" else [],
        "decide": lambda *args: recorded.append(args),
        "predict": predict,
        "approve_review": lambda customer_id, officer: None,
        "reject_review": lambda customer_id, officer: rejected.append(customer_id),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(api, name, fake)
    return recorded


def _app() -> None:
    from views import officer

    officer.render("officer@example.com", "token")


def _start() -> AppTest:
    return AppTest.from_function(_app, default_timeout=TIMEOUT).run()


def _show(app: AppTest, view: str) -> None:
    """What clicking a drawer entry does."""
    app.session_state["active_view"] = view
    app.run()


def _open_chat(app: AppTest) -> None:
    app.button(key="loana_launch_button").click().run()


def _text(app: AppTest) -> str:
    return " ".join(
        [element.value for element in app.markdown]
        + [element.value for element in app.subheader]
    )


def _customer_chat(app: AppTest) -> list:
    return [box for box in app.chat_input if box.key == "officer_ask"]


def _command(app: AppTest, text: str) -> None:
    app.chat_input(key="officer_command").set_value(text).run()


def test_landing_opens_with_loanas_briefing_and_one_command_bar(faked_api):
    app = _start()

    assert not app.exception
    assert "officer_customer_id" not in app.session_state
    assert app.chat_input(key="officer_command").placeholder.startswith("Ask LOANA")
    text = _text(app)
    assert "Worklist" in text and "Triage assistant" in text
    assert "Good " in text
    assert "Customers asking for a human review" not in text
    # The briefing points at the groups, not at one customer.
    assert "Pick a group below" in text
    assert "Start with" not in text
    assert not [button for button in app.button if button.key == "officer_lead"]
    # The worklist is already filled with the first group.
    assert app.session_state["officer_cohort"]["total"] == 41
    assert app.session_state["officer_cohort_filter"] == _briefing()["cohorts"][0]["filter"]
    assert _customer_chat(app) == []


def test_a_count_tile_pulls_its_group(faked_api, monkeypatch):
    asked = []
    monkeypatch.setattr(api, "cohort", lambda criteria: asked.append(criteria) or _cohort(criteria))
    app = _start()

    assert app.button(key="officer_tile_0").label.endswith("Getting worse, 2+ months behind")
    assert app.button(key="officer_tile_1").disabled
    assert "Waiting for a review" in app.button(key="officer_tile_waiting").label
    app.button(key="officer_tile_0").click().run()

    assert not app.exception
    assert asked[-1] == _briefing()["cohorts"][0]["filter"]


def test_loana_is_sent_the_filter_on_screen(faked_api, monkeypatch):
    sent = []
    fake = api.triage

    def triage(messages, asked_by=None, current_filter=None):
        sent.append(current_filter)
        return fake(messages)

    monkeypatch.setattr(api, "triage", triage)
    app = _start()
    _command(app, "only those using 90% of their limit")

    assert sent[-1] == _briefing()["cohorts"][0]["filter"]
    # Her answer replaces it.
    assert app.session_state["officer_cohort_filter"] == {"limit": 5}


def test_asking_loana_fills_the_worklist_without_a_written_reply(faked_api):
    app = _start()
    _command(app, "2+ months behind")

    assert not app.exception
    assert app.session_state["officer_cohort"]["total"] == 41
    assert not app.chat_message
    assert not app.warning


def test_the_prompt_stays_in_the_bar_after_searching(faked_api, monkeypatch):
    sent = []
    fake = api.triage
    monkeypatch.setattr(
        api, "triage", lambda messages, **kwargs: sent.append(messages) or fake(messages)
    )
    app = _start()
    _command(app, "2+ months behind")

    assert not app.exception
    assert app.chat_input(key="officer_command").proto.value == "2+ months behind"
    # Kept for editing, not sent again.
    app.run()
    assert len(sent) == 1


def test_the_worklist_pages_through_every_match(faked_api, monkeypatch):
    asked = []
    monkeypatch.setattr(
        api, "cohort",
        lambda criteria, offset=0: asked.append(offset) or _cohort(criteria),
    )
    app = _start()
    assert app.button(key="officer_previous_page").disabled
    app.button(key="officer_next_page").click().run()

    assert not app.exception
    assert asked[-1] == 10
    assert "Page 2 of 5" in _text(app)
    app.button(key="officer_previous_page").click().run()
    assert asked[-1] == 0


def test_every_row_opens_the_user_dashboard(faked_api):
    app = _start()
    button = app.button(key="officer_open_id-222")

    assert button.label == "View user dashboard →"
    button.click().run()
    assert app.session_state["officer_customer_id"] == "id-222"


def test_ticking_a_row_enables_predict_selected(faked_api):
    app = _start()
    tick = next(box for box in app.checkbox if box.key.endswith("_id-222"))
    tick.check().run()

    assert app.button(key="officer_predict_selected").label == "Predict selected (1)"
    assert not app.button(key="officer_predict_selected").disabled


def test_a_just_scored_customer_opens_their_analysis_and_the_worklist_survives(faked_api):
    app = _start()
    app.session_state["officer_just_scored"] = [
        {"customer_id": "id-222", "label": "Omar Fares · 222", "risk_band": "High",
         "flagged": True}
    ]
    app.run()

    assert "Scored 1" in _text(app)
    app.button(key="officer_scored_id-222").click().run()

    assert not app.exception
    assert app.session_state["officer_customer_id"] == "id-222"

    _show(app, "dashboard")

    assert app.session_state["officer_cohort"]["total"] == 41
    assert app.button(key="officer_scored_id-222") is not None


def test_a_search_lists_matches_and_opens_nothing_until_one_is_picked(faked_api):
    app = _start()
    _command(app, "111")

    assert not app.exception
    assert "officer_customer_id" not in app.session_state
    assert "officer_triage_chat" not in app.session_state
    assert _customer_chat(app) == []

    app.button(key="officer_pick_id-111").click().run()

    assert app.session_state["officer_customer_id"] == "id-111"
    assert "LOANA AI" not in _text(app)
    assert len(app.chat_input) == 0

    _open_chat(app)

    assert "LOANA AI" in _text(app)
    assert "Financial Health Copilot" in _text(app)

    app.button(key="loana_close").click().run()

    assert "LOANA AI" not in _text(app)
    assert len(app.chat_input) == 0


def test_a_group_request_goes_to_loana_not_search(faked_api, monkeypatch):
    searched = []
    monkeypatch.setattr(api, "search_customers", lambda q, limit=10: searched.append(q) or [])
    app = _start()
    _command(app, "customers getting worse")

    assert searched == []
    assert app.session_state["officer_cohort"]["total"] == 41


def test_review_opens_the_customer_with_the_unread_alert_and_thread(faked_api):
    app = _start()
    _show(app, "chat")

    app.button(key="approve_r1").click().run()

    assert not app.exception
    assert app.session_state["officer_conversation_id"] == "id-111"
    text = _text(app)
    # The same chat card the cardholder sees, with a way back to the worklist.
    assert app.button(key="officer_conversation_dashboard").label == "Maya Haddad"
    assert "Submitted" in text
    assert app.button(key="back_to_dashboard").label.endswith("Back to worklist")
    assert app.button(key="officer_record_id-111").label == "Issue decision"

    app.button(key="officer_conversation_dashboard").click().run()
    text = _text(app)
    assert "1 unanswered request from this customer" in text
    assert "What would change the rating" in text
    assert "Pay 500 this month" in text
    assert "What the model saw" not in text and "What the customer says" not in text


def test_the_dashboard_has_no_chat_box_or_review_link(faked_api):
    app = _start()
    _command(app, "222")
    app.button(key="officer_pick_id-222").click().run()

    assert "officer_note_id-222" not in [area.key for area in app.text_area]
    assert "officer_message_id-222" not in [button.key for button in app.button]


def test_back_to_worklist_returns_to_the_landing(faked_api):
    app = _start()
    _show(app, "chat")
    app.button(key="approve_r1").click().run()
    app.button(key="back_to_dashboard").click().run()

    assert app.chat_input(key="officer_command") is not None


def test_open_conversation_opens_it_in_the_drawer_not_as_a_customer(faked_api):
    app = _start()
    _show(app, "chat")

    app.button(key=[b.key for b in app.button if b.key.startswith("approve_")][0]).click().run()

    assert app.session_state["officer_conversation_id"] == "id-111"
    assert "officer_customer_id" not in app.session_state or not app.session_state["officer_customer_id"]


def test_a_customer_link_in_the_address_never_opens_a_customer(faked_api):
    app = AppTest.from_function(_app, default_timeout=TIMEOUT)
    app.query_params["customer"] = "111"
    app.run()

    assert "officer_customer_id" not in app.session_state
    assert _customer_chat(app) == []


def test_recording_a_review_outcome_needs_a_justification_and_names_the_customer(
    faked_api,
):
    app = _start()
    _show(app, "chat")
    app.button(key="approve_r1").click().run()

    app.button(key="officer_record_id-111").click().run()
    assert "note is required" in app.error[0].value
    assert faked_api == []

    app.text_area(key="officer_note_id-111").set_value("Late transfer, confirmed.").run()
    app.button(key="officer_record_id-111").click().run()

    assert not app.exception
    assert faked_api == [
        ("id-111", "officer@example.com", "no_action", "Late transfer, confirmed.", "High")
    ]
    message = app.success[0].value
    assert "Maya Haddad" in message
    assert "review closed" in message
    assert app.text_area(key="officer_note_id-111").value == ""


def test_the_officer_sets_the_risk_level_with_the_decision(faked_api):
    app = _start()
    _show(app, "chat")
    app.button(key="approve_r1").click().run()

    assert "officer_attach_all_id-111" not in [b.key for b in app.button]
    app.selectbox(key="officer_band_id-111").select("Low").run()
    app.text_area(key="officer_note_id-111").set_value("Paid in full.").run()
    app.button(key="officer_record_id-111").click().run()

    assert not app.exception
    assert faked_api[-1][-1] == "Low"
    assert "risk level set to Low" in app.success[0].value


def test_rejecting_a_request_declines_it_without_opening_the_chat(faked_api):
    app = _start()
    _show(app, "chat")
    app.button(key="reject_r1").click().run()

    assert not app.exception
    assert faked_api.rejected == ["id-111"]
    assert "officer_conversation_id" not in app.session_state or not app.session_state["officer_conversation_id"]


def test_the_assistant_says_it_is_not_connected_and_keeps_the_layout(faked_api, monkeypatch):
    def unreachable(customer_id, messages):
        raise api.ServiceUnavailable("down")

    monkeypatch.setattr(api, "officer_chat", unreachable)
    app = _start()
    _show(app, "chat")
    app.button(key="approve_r1").click().run()
    _open_chat(app)

    app.chat_input(key="officer_ask").set_value("Why flagged?").run()

    assert not app.exception
    assert "Assistant not connected yet." in [info.value for info in app.info]
    assert app.session_state["officer_chat_id-111"] == []
    assert "LOANA AI" in _text(app)


def test_chat_history_is_kept_per_customer(faked_api, monkeypatch):
    monkeypatch.setattr(
        api, "officer_chat",
        lambda customer_id, messages: {"reply": f"About {customer_id}", "note": ""},
    )
    app = _start()
    _show(app, "chat")
    app.button(key="approve_r1").click().run()
    _open_chat(app)
    app.chat_input(key="officer_ask").set_value("Why flagged?").run()

    assert [m["content"] for m in app.session_state["officer_chat_id-111"]] == [
        "Why flagged?", "About id-111",
    ]

    _show(app, "dashboard")
    _command(app, "222")
    app.button(key="officer_pick_id-222").click().run()

    assert app.session_state["officer_customer_id"] == "id-222"
    assert app.session_state["officer_chat_id-222"] == []
    assert len(app.session_state["officer_chat_id-111"]) == 2
    assert "About id-111" not in _text(app)


def test_the_prediction_survives_closing_and_reopening_the_customer(faked_api):
    app = _start()
    _show(app, "chat")
    app.button(key="approve_r1").click().run()
    app.session_state["prediction_id-111"] = {"probability": 0.5}

    _show(app, "dashboard")
    assert "Worklist" in _text(app)

    _command(app, "111")
    app.button(key="officer_pick_id-111").click().run()

    assert app.session_state["officer_customer_id"] == "id-111"
    assert app.session_state["prediction_id-111"] == {"probability": 0.5}


def test_the_customer_header_switches_between_overview_and_risk_assessment(faked_api):
    app = _start()
    _command(app, "111")
    app.button(key="officer_pick_id-111").click().run()

    # Opens on the overview: figures and history, no model and no entry card.
    assert app.button(key="customer_mode_overview").proto.type == "primary"
    assert app.button(key="customer_mode_risk").proto.type == "secondary"
    text = _text(app)
    assert "Maya Haddad" in text and "Account 111" in text
    assert "Six months of bills against payments" in text
    assert "open_prediction" not in [b.key for b in app.button]
    assert "predict_next_payment" not in [b.key for b in app.button]

    app.button(key="customer_mode_risk").click().run()
    assert app.session_state["active_view"] == "customer"
    assert app.button(key="customer_mode_risk").proto.type == "primary"
    # Nothing run yet: the button alone.
    assert app.button(key="predict_next_payment").label == "Run prediction"
    text = _text(app)
    assert "behavioural drivers (SHAP)" in text
    assert "Why this score" not in text and "Why this prediction matters" not in text
    assert "loana_launch_button" not in [b.key for b in app.button]

    app.button(key="predict_next_payment").click().run()
    text = _text(app)
    assert "70%" in text and "Last month was late" in text
    assert "1 of 2 factors raise the risk, 1 lower it." in text
    assert "▲ raises the risk, ▼ lowers it, strongest first." in " ".join(
        c.value for c in app.caption
    )

    app.button(key="prediction_follow_up").click().run()
    assert app.button(key="customer_mode_overview").proto.type == "primary"


def test_a_reset_empties_the_page_even_for_a_score_run_this_session(faked_api):
    app = _start()
    _command(app, "111")
    app.button(key="officer_pick_id-111").click().run()
    app.button(key="customer_mode_risk").click().run()
    app.button(key="predict_next_payment").click().run()
    assert "Why this score" in _text(app)

    faked_api.stored.clear()
    app.run()

    assert app.button(key="predict_next_payment").label == "Run prediction"
    assert "Why this score" not in _text(app)


def test_a_large_backlog_is_capped_in_messages(faked_api, monkeypatch):
    backlog = [
        {
            "request_id": f"r{number}", "customer_id": f"id-{number}",
            "account_number": str(number), "full_name": f"Customer {number}",
            "requested_at": (NOW - timedelta(minutes=number)).isoformat(),
            "reason": "Please look.", "status": "pending",
        }
        for number in range(5000)
    ]
    monkeypatch.setattr(api, "review_requests", lambda: backlog)
    monkeypatch.setattr(api, "customer_detail", lambda customer_id: {"latest_prediction": None})
    app = _start()
    _show(app, "chat")

    assert not app.exception
    assert "5000 waiting" in " ".join(c.value for c in app.caption)
    assert len([b for b in app.button if b.key.startswith("approve_")]) == 10
    assert "4,990 more are waiting" in " ".join(c.value for c in app.caption)
