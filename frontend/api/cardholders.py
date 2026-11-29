"""What the cardholder screens read and do. Every call carries the caller's token."""
import streamlit as st

from . import officer
from .client import CHAT_TIMEOUT_SECONDS, request


@st.cache_data(ttl=10, show_spinner=False)
def cardholder(customer_id: str, token: str) -> dict:
    """Deliberately narrower than the officer's view: no probability is sent."""
    # The token is an argument rather than read from session state here, so it is
    # part of the cache key: two cardholders must never share a response.
    return request(f"/cardholders/{customer_id}", token=token)


def report_issue(token: str, kind: str, details: str) -> dict:
    """Store a problem or feedback from the signed-in person. Never cached."""
    return request("/issue-reports", payload={"kind": kind, "details": details}, token=token)


def request_prediction(customer_id: str, token: str) -> dict:
    """Run and store a prediction for this cardholder; never cached."""
    view = request(f"/cardholders/{customer_id}/prediction", payload={}, token=token)
    cardholder.clear()
    return view


def request_review(customer_id: str, token: str, reason: str) -> dict:
    """Send the loan officer a message; it opens (or reopens) the conversation."""
    sent = request(
        f"/cardholders/{customer_id}/review-request",
        payload={"reason": reason},
        token=token,
    )
    officer.review_requests.clear()
    officer.thread.clear()
    return sent


def cardholder_thread(customer_id: str, token: str) -> list[dict]:
    """The same thread the officer reads. Never cached, so a reply shows on the next run."""
    return request(f"/cardholders/{customer_id}/thread", token=token)


@st.cache_data(ttl=60, show_spinner=False)
def recourse(customer_id: str, token: str) -> dict:
    """The smallest change that would move this account to a better band.

    Cached longer than the account itself: the search runs the model dozens of
    times, and the answer only moves when the account's own figures do.
    """
    return request(f"/cardholders/{customer_id}/recourse", token=token)


def chat(customer_id: str, token: str, messages: list[dict]) -> dict:
    """The assistant's next turn. Never cached: every turn is a new question."""
    return request(
        f"/cardholders/{customer_id}/chat",
        payload={"messages": messages},
        token=token,
        timeout=CHAT_TIMEOUT_SECONDS,
    )
