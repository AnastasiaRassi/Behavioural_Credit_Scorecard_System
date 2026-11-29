"""The cardholder's message thread with the loan officer, with the API faked out."""
import pytest
from streamlit.testing.v1 import AppTest

import api

TIMEOUT = 30
ID = "id-1"
SENT_AT = "2026-11-07T10:00:00+00:00"


def _account() -> dict:
    return {
        "needs_attention": False, "risk_band": "Low", "reasons": [], "history": [],
        "credit_limit": 1000.0, "current_balance": 100.0, "last_payment": 100.0,
        "months_in_arrears": 0,
    }


def _message(body: str, status: str = "pending") -> dict:
    return {
        "id": body, "kind": "message", "at": SENT_AT, "author": "Maya",
        "body": body, "action": None, "status": status,
    }


def _decision(body: str) -> dict:
    return {
        "id": body, "kind": "decision", "at": SENT_AT, "author": "Officer",
        "body": body, "action": "monitor", "status": None,
    }


@pytest.fixture
def faked_api(monkeypatch):
    """Returns the messages sent and the thread the API reports."""
    sent, entries = [], []

    def request_review(customer_id, token, reason):
        sent.append((customer_id, reason))
        entries.append(_message(reason))
        return {}

    monkeypatch.setattr(api, "cardholder", lambda customer_id, token: _account())
    monkeypatch.setattr(
        api, "chat",
        lambda *args: {"reply": "Hello", "note": "", "disclaimer": "Careful."},
    )
    monkeypatch.setattr(api, "cardholder_thread", lambda customer_id, token: list(entries))
    monkeypatch.setattr(api, "request_review", request_review)
    return sent, entries


def _app() -> None:
    import streamlit as st

    from ui import nav
    from views import cardholder

    st.session_state.setdefault(nav.VIEW_KEY, nav.CHAT)
    cardholder.render("token", "id-1")


def _dashboard_app() -> None:
    import streamlit as st

    from ui import loana
    from views import cardholder

    st.session_state.setdefault(loana.OPEN_STATE, True)  # Loana's chat card open
    cardholder.render("token", "id-1")


def _start() -> AppTest:
    return AppTest.from_function(_app, default_timeout=TIMEOUT).run()


def _captions(app: AppTest) -> str:
    return " ".join(caption.value for caption in app.caption)


def _markdown(app: AppTest) -> str:
    return " ".join(element.value for element in app.markdown)


def test_a_message_is_sent_shown_in_the_thread_and_the_box_cleared(faked_api):
    sent, _ = faked_api
    app = _start()

    assert not app.exception
    app.text_area(key=f"review_comment_{ID}").set_value("Please check it.").run()
    app.button(key=f"review_send_{ID}").click().run()

    assert sent == [(ID, "Please check it.")]
    assert "Please check it." in _markdown(app)
    assert "reply on this page" in _captions(app)
    assert "Submitted" in _markdown(app)
    assert app.text_area(key=f"review_comment_{ID}").value == ""


def test_a_blank_message_is_not_sent(faked_api):
    sent, _ = faked_api
    app = _start()

    app.button(key=f"review_send_{ID}").click().run()

    assert sent == []
    assert "describe what you would like reviewed" in app.error[0].value


def test_a_decision_closes_the_conversation_but_the_box_stays(faked_api):
    _, entries = faked_api
    entries.extend([_message("Already asked.", "resolved"), _decision("Monitoring it.")])
    app = _start()

    text = _markdown(app)
    assert "Already asked." in text and "Monitoring it." in text
    assert "Decision issued" in text and "Monitor" in text
    assert "review is complete" in text
    assert app.text_area(key=f"review_comment_{ID}") is not None


def test_message_bodies_are_escaped(faked_api):
    _, entries = faked_api
    entries.append(_message("<script>alert(1)</script>"))
    app = _start()

    assert "<script>" not in _markdown(app)


def test_a_quick_prompt_fills_the_box_without_sending(faked_api):
    sent, _ = faked_api
    app = _start()

    app.button(key=f"chip_{ID}_0").click().run()

    assert "statement" in app.text_area(key=f"review_comment_{ID}").value
    assert sent == []


def test_the_assistant_fallback_note_is_not_shown_to_a_cardholder(faked_api, monkeypatch):
    monkeypatch.setattr(
        api, "chat",
        lambda *args: {"reply": "Your account is rated High.", "note": "Standard answer: internal",
                       "disclaimer": "Careful."},
    )
    app = AppTest.from_function(_dashboard_app, default_timeout=TIMEOUT).run()
    app.chat_input[0].set_value("Why was I flagged?").run()

    assert "Your account is rated High." in _markdown(app)
    assert "Standard answer" not in _markdown(app) + _captions(app)


def test_an_unscored_cardholder_is_told_so_rather_than_shown_an_outage(faked_api, monkeypatch):
    def not_queued(customer_id, token):
        raise api.ServiceUnavailable("404", status=404, code="RESOURCE_NOT_FOUND")

    monkeypatch.setattr(api, "cardholder", not_queued)
    app = AppTest.from_function(_dashboard_app, default_timeout=TIMEOUT).run()

    assert "six full months" in app.info[0].value
    assert not app.error


def test_the_prediction_page_never_shows_the_probability(
    faked_api, monkeypatch
):
    reasons = [{"feature": "PAY_1", "description": "Last month was late", "raises_risk": True}]
    monkeypatch.setattr(
        api, "cardholder", lambda customer_id, token: {**_account(), "reasons": reasons}
    )
    app = AppTest.from_function(_dashboard_app, default_timeout=TIMEOUT).run()
    assert "See what is driving it" not in _markdown(app)
    assert "open_prediction" not in [b.key for b in app.button]

    app.session_state["active_view"] = "prediction"
    app.run()
    # Stylesheets are markdown too, and their `100%` widths are not a probability.
    text = " ".join(m.value for m in app.markdown if not m.value.startswith("<style>"))
    assert "Why this score" in text and "Last month was late" in text
    assert "Low risk" in text and "%" not in text
    assert "▲ raises the risk" in _captions(app)
    assert "predict_next_payment" not in [b.key for b in app.button]

    app.button(key="prediction_ask_loana").click().run()
    assert app.session_state["loana_open"] is True

    app.button(key="prediction_follow_up").click().run()
    assert app.session_state["active_view"] == "chat"


def test_an_unpredicted_account_shows_no_notice_and_no_button(faked_api, monkeypatch):
    monkeypatch.setattr(
        api, "cardholder",
        lambda customer_id, token: {**_account(), "predicted": False, "risk_band": None},
    )
    app = AppTest.from_function(_dashboard_app, default_timeout=TIMEOUT).run()

    assert "No prediction yet" not in " ".join(m.value for m in app.markdown)
    assert not [b for b in app.button if b.key == "get_prediction"]
    assert [b for b in app.button if b.key == "loana_close"]  # the chat card is there


def test_an_unpredicted_prediction_page_holds_only_the_run_button(faked_api, monkeypatch):
    account = {**_account(), "predicted": False, "risk_band": None}
    monkeypatch.setattr(api, "cardholder", lambda customer_id, token: dict(account))
    monkeypatch.setattr(
        api, "request_prediction",
        lambda customer_id, token: account.update(predicted=True, risk_band="Low"),
    )
    app = AppTest.from_function(_dashboard_app, default_timeout=TIMEOUT)
    app.session_state["active_view"] = "prediction"
    app.run()

    assert [(b.key, b.label) for b in app.button] == [("predict_next_payment", "Run prediction")]
    assert not app.chat_input
    assert all(m.value.startswith("<style>") for m in app.markdown)

    app.button(key="predict_next_payment").click().run()

    assert "Why this score" in _markdown(app) and "Low risk" in _markdown(app)
    assert "predict_next_payment" not in [b.key for b in app.button]
