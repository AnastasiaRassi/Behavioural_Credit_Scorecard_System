"""Request a human review: the case record and the form that submits a request."""
import streamlit as st

import api
from theme import stylesheet
from ui import nav, review, thread
from ui.components import show

REVIEW_COMMENT_MAX = 2000

# Starters for an empty conversation; clicking one fills the box, it never sends.
QUICK_PROMPTS = (
    "I would like my latest statement reviewed.",
    "I would like to discuss my repayment options.",
    "I believe there is an error on my account.",
)


def render(token: str, customer_id: str) -> None:
    """The human review request page, as the whole workspace."""
    stylesheet("chat_page.css")
    nav.back_button()
    _human_review(token, customer_id)


def _human_review(token: str, customer_id: str) -> None:
    """Request a human review: the case record, then a form to submit a request.

    Offered to everyone, flagged or not. A decision completes the review;
    submitting again opens a new one.
    """
    try:
        entries = api.cardholder_thread(customer_id, token)
    except api.ServiceUnavailable:
        st.caption("Review requests are unavailable right now.")
        return

    closed = review.is_closed(entries)
    with st.container(key="chat_card"):
        show(
            f'<div class="chat-head"><b>Request a human review</b>{thread.status_chip(entries)}</div>'
        )
        with st.container(key="chat_messages"):
            if entries:
                thread.draw(entries, "cardholder")
            else:
                _empty_state(customer_id)
            if closed:
                show(
                    '<div class="chat-closed"><b>This review is complete</b>'
                    "<span>Submit a new request below if you would like another review.</span></div>"
                )

        with st.container(key="chat_composer"):
            st.text_area(
                "What would you like reviewed?",
                key=f"review_comment_{customer_id}",
                placeholder="Describe what you would like a loan officer to look at.",
                max_chars=REVIEW_COMMENT_MAX,
                height=80,
            )
            st.button(
                "Submit request", key=f"review_send_{customer_id}", type="primary",
                on_click=_send, args=(token, customer_id),
            )
            st.caption(
                "A loan officer will review your request and reply on this page. "
                "No decision is made automatically."
            )
        problem = st.session_state.pop(f"review_problem_{customer_id}", None)
        if problem:
            st.error(problem)


def _empty_state(customer_id: str) -> None:
    """Icon, what happens next and a few starters, before anything has been submitted."""
    show(
        '<div class="chat-empty"><div class="chat-empty-icon">&#128196;</div>'
        "<b>No review requests yet</b>"
        "<span>Ask a loan officer to look again at your account or at a rating. "
        "Your request goes to the officer reviewing your account, and their decision "
        "will appear here.</span></div>"
    )
    with st.container(key="chat_chips"):
        for index, prompt in enumerate(QUICK_PROMPTS):
            st.button(
                prompt, key=f"chip_{customer_id}_{index}",
                on_click=_fill, args=(customer_id, prompt),
            )


def _fill(customer_id: str, prompt: str) -> None:
    st.session_state[f"review_comment_{customer_id}"] = prompt


def _send(token: str, customer_id: str) -> None:
    """A callback, so the box can be cleared once the request is submitted."""
    key = f"review_comment_{customer_id}"
    comment = st.session_state.get(key, "").strip()
    if not comment:
        st.session_state[f"review_problem_{customer_id}"] = (
            "Please describe what you would like reviewed."
        )
        return
    try:
        api.request_review(customer_id, token, comment)
    except api.ServiceUnavailable as exception:
        st.session_state[f"review_problem_{customer_id}"] = str(exception)
        return
    st.session_state[key] = ""
