"""The officer screen's session keys, and opening a customer or a conversation."""
import streamlit as st

import api
from ui import nav, review

UNREAD_CAP = 9

CUSTOMER_KEY = "officer_customer_id"

CONVERSATION_KEY = "officer_conversation_id"

# Only the triage turns, which are what Loana is sent; searches are not.
TRIAGE_CHAT_KEY = "officer_triage_chat"

COMMAND_KEY = "officer_command"

SUBMITTED_KEY = "officer_command_submitted"

LAST_COMMAND_KEY = "officer_command_last"

BRIEFING_KEY = "officer_briefing"

# The briefing types itself out once per session, then stays still.
BRIEFED_KEY = "officer_briefed"

WARNING_KEY = "officer_command_warning"

SEARCH_KEY = "officer_search"

COHORT_KEY = "officer_cohort"

COHORT_FILTER_KEY = "officer_cohort_filter"

OFFSET_KEY = "officer_cohort_offset"

# Ticks are widgets, so resetting them needs fresh keys.
EDITOR_VERSION_KEY = "officer_cohort_editor_version"

TICK_PREFIX = "officer_tick_"

COHORT_ERROR_KEY = "officer_cohort_error"

JUST_SCORED_KEY = "officer_just_scored"

NOTICE_KEY = "officer_notice"

# Widget state Streamlit drops when its widget is not drawn (another customer,
# another view). Re-assigned each run so a half-typed note survives the detour.
KEPT_PREFIXES = ("officer_note_", TICK_PREFIX)


def keep_widget_state() -> None:
    for key in list(st.session_state):
        if key.startswith(KEPT_PREFIXES):
            st.session_state[key] = st.session_state[key]


def select(customer_id: str | None) -> None:
    """Open this customer, or None to go back to the landing page.

    Used as a button callback, which is the only way a customer is ever opened.
    """
    st.session_state[CUSTOMER_KEY] = customer_id
    st.session_state.pop(NOTICE_KEY, None)
    # Navigate even when already selected: the customer can be open in the drawer
    # while another view (e.g. their conversation) is showing.
    if customer_id:
        nav.go(nav.CUSTOMER)


def open_conversation(customer_id: str) -> None:
    st.session_state[CONVERSATION_KEY] = customer_id
    st.session_state.pop(NOTICE_KEY, None)
    nav.go(nav.CONVERSATION)


def all_requests() -> list[dict]:
    """Every open cardholder message; empty when the service is down, so the page still draws."""
    try:
        return api.review_requests()
    except api.ServiceUnavailable:
        return []


def open_request_for(customer_id: str) -> dict | None:
    """This customer's open conversation. Without one the page is a plain profile."""
    for item in review.conversations(all_requests()):
        if item["customer_id"] == customer_id:
            return item
    return None


def name_of(customer_id: str | None) -> str | None:
    if not customer_id:
        return None
    try:
        detail = api.customer_detail(customer_id)
    except api.ServiceUnavailable:
        return "Customer"
    return detail.get("full_name") or f"Customer {detail['account_number']}"


def match_label(match: dict) -> str:
    return f"{match['full_name']} · {match['account_number']}"
