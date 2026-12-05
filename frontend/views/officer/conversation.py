"""The officer's side of a review: the shared thread and the decision form."""
import streamlit as st

import api
from theme import stylesheet
from ui import nav, review, thread
from ui.components import show
from ui.errors import guard
from views.officer import state
from views.officer.state import NOTICE_KEY


def render(customer_id: str, officer_email: str) -> None:
    """The officer's side of the review, in the same card the cardholder sees.

    An officer's reply is a decision with a note, so the form issues a decision.
    The cardholder reads the same record.
    """
    stylesheet("chat_page.css")
    nav.back_button("Back to worklist")
    try:
        detail = api.customer_detail(customer_id)
        entries = api.thread(customer_id)
    except api.ServiceUnavailable as exception:
        guard(exception)
        return

    name = detail.get("full_name") or f"Customer {detail['account_number']}"
    open_request = state.open_request_for(customer_id) is not None
    closed = review.is_closed(entries)
    badge = thread.status_chip(entries)
    with st.container(key="chat_card"):
        with st.container(key="chat_head"):
            title, status = st.columns([5, 1.4], vertical_alignment="center")
            # The name pill is the way to the customer's dashboard; the hint sits beside it.
            with title.container(horizontal=True, vertical_alignment="center"):
                st.button(
                    name, key="officer_conversation_dashboard", type="tertiary",
                    on_click=state.select, args=(customer_id,),
                )
                st.markdown(
                    '<span class="chat-pill-hint">Click the name to see their dashboard</span>',
                    unsafe_allow_html=True,
                )
            status.markdown(f'<div class="chat-head-status">{badge}</div>', unsafe_allow_html=True)
        with st.container(key="chat_messages"):
            if entries:
                thread.draw(entries, "officer")
            else:
                show(
                    '<div class="chat-empty"><div class="chat-empty-icon">&#128196;</div>'
                    "<b>No review requests yet</b>"
                    f"<span>A decision you issue reaches {name} under Officer reviews, "
                    "recorded on the account.</span></div>"
                )
            if closed:
                show(
                    '<div class="chat-closed"><b>This review is complete</b>'
                    "<span>It reopens when the customer submits a new request.</span></div>"
                )

        with st.container(key="chat_composer"):
            level, box, send = st.columns([1.4, 6, 1.3], vertical_alignment="bottom")
            # Widgets rather than a form: a form's unsent text never reaches session
            # state, so it could not survive a trip to another view.
            band_key = f"officer_band_{customer_id}"
            st.session_state.setdefault(band_key, review.current_band(detail))
            level.selectbox("Risk level", review.RISK_BANDS, key=band_key)
            box.text_area(
                "Decision note", key=f"officer_note_{customer_id}",
                placeholder=f"Explain the decision to {name}, in words they will understand...",
                label_visibility="collapsed", height=80,
            )
            send.button(
                "Issue decision", type="primary", key=f"officer_record_{customer_id}", width="stretch",
                on_click=_record,
                args=(customer_id, officer_email, detail.get("full_name"),
                      detail["account_number"], open_request),
            )

    notice = st.session_state.get(NOTICE_KEY)
    if notice and notice["customer_id"] == customer_id:
        (st.success if notice["ok"] else st.error)(notice["text"])


def _record(
    customer_id: str, officer_email: str, name: str | None,
    account_number: str, from_request: bool,
) -> None:
    """Save the reply as a decision. A callback, so it can clear the note that was just sent."""
    action = review.DEFAULT_ACTION
    band = st.session_state.get(f"officer_band_{customer_id}")
    note_key = f"officer_note_{customer_id}"
    justification = st.session_state.get(note_key, "")

    def notify(ok: bool, text: str) -> None:
        st.session_state[NOTICE_KEY] = {
            "customer_id": customer_id, "ok": ok, "text": text,
        }

    if not justification.strip():
        notify(False, "A note is required before a decision can be recorded.")
        return

    try:
        api.decide(customer_id, officer_email, action, justification, band)
    except api.ServiceUnavailable as exception:
        notify(False, str(exception))
        return

    st.session_state[note_key] = ""
    who = f"**{name}** (account {account_number})" if name else f"account **{account_number}**"
    outcome = (
        "Decision issued and review closed" if from_request else "Decision issued"
    )
    notify(True, f"{outcome} for {who}: risk level set to {band}.")
