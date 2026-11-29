"""What the loan officer screens read and do: search, predict, triage, reviews, decisions."""
import streamlit as st

from . import cardholders
from .client import CHAT_TIMEOUT_SECONDS, get, post, request


@st.cache_data(ttl=30, show_spinner=False)
def search_customers(q: str, limit: int = 25) -> list[dict]:
    """Find a customer by name, email or account number."""
    return get("/officer/customers", q=q, limit=limit)


@st.cache_data(ttl=10, show_spinner=False)
def customer_detail(customer_id: str) -> dict:
    return get(f"/officer/customers/{customer_id}")


def predict(customer_id: str, scored_by: str) -> dict:
    """The officer's predict action. Stores a prediction, so never cached."""
    return post(f"/officer/customers/{customer_id}/predict", scored_by=scored_by)


def predict_selected(customer_ids: list[str], scored_by: str) -> list[dict]:
    """Predict for up to ten ticked customers. Stores each score, so never cached."""
    return request(
        "/officer/predictions",
        payload={"customer_ids": customer_ids, "scored_by": scored_by},
        timeout=CHAT_TIMEOUT_SECONDS,
    )


@st.cache_data(ttl=300, show_spinner=False)
def briefing() -> dict:
    """Loana's opening: text, and each quick cohort's label, filter and size.
    The backend stores one per day, so this is a short cache over a daily copy."""
    return get("/officer/briefing")


def cohort(criteria: dict, offset: int = 0) -> dict:
    """The customers a triage filter selects: description, total, rows. Not cached:
    a row's latest band changes as soon as anyone predicts."""
    return request(f"/officer/cohort?offset={offset}", payload=criteria)


def triage(
    messages: list[dict], asked_by: str | None = None, current_filter: dict | None = None
) -> dict:
    """Loana's triage turn: reply, source, note, filter and the cohort it selects."""
    return request(
        "/officer/triage",
        payload={"messages": messages, "asked_by": asked_by, "current_filter": current_filter},
        timeout=CHAT_TIMEOUT_SECONDS,
    )


@st.cache_data(ttl=5, show_spinner=False)
def review_requests() -> list[dict]:
    """Customers waiting for a human review: request_id, customer_id, account_number,
    full_name, requested_at, reason, status (pending or in_review)."""
    return get("/officer/review-requests")


def officer_chat(customer_id: str, messages: list[dict]) -> dict:
    """The officer assistant's next turn. Never cached.

    Its own endpoint, not the cardholder's: the two are scoped to different readers.
    """
    return request(
        f"/officer/customers/{customer_id}/chat",
        payload={"messages": messages},
        timeout=CHAT_TIMEOUT_SECONDS,
    )


def decide(
    customer_id: str, decided_by: str, action: str, justification: str,
    risk_band: str | None = None,
) -> dict:
    """Record a decision, setting the risk level when given; the backend also closes
    the customer's open conversation."""
    decision = post(
        f"/officer/customers/{customer_id}/decisions",
        {
            "decided_by": decided_by, "action": action,
            "justification": justification, "risk_band": risk_band,
        },
    )
    _refresh_reviews()
    return decision


def approve_review(customer_id: str, decided_by: str) -> None:
    """Accept the customer's waiting requests so the conversation can open."""
    post(f"/officer/customers/{customer_id}/review-requests/approve", {"decided_by": decided_by})
    _refresh_reviews()


def reject_review(customer_id: str, decided_by: str) -> None:
    """Decline the customer's open requests; no decision is issued."""
    post(f"/officer/customers/{customer_id}/review-requests/reject", {"decided_by": decided_by})
    _refresh_reviews()


def _refresh_reviews() -> None:
    decisions.clear()
    thread.clear()
    review_requests.clear()
    customer_detail.clear()
    cardholders.cardholder.clear()


@st.cache_data(ttl=5, show_spinner=False)
def thread(customer_id: str) -> list[dict]:
    """The account's messages and decisions, oldest first: id, kind (message or
    decision), at, author, body, action (decisions), status (messages)."""
    return get(f"/officer/customers/{customer_id}/thread")


@st.cache_data(ttl=5, show_spinner=False)
def decisions(customer_id: str) -> list[dict]:
    return get(f"/officer/customers/{customer_id}/decisions")
