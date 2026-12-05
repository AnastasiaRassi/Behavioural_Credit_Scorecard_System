"""The command bar: a name or account finds a customer, anything else asks Loana for a cohort."""
import re

import streamlit as st

import api
from ui.components import guard
from ui.formatting import markdown_safe
from views.officer import state, worklist
from views.officer.state import (
    COHORT_FILTER_KEY,
    COMMAND_KEY,
    LAST_COMMAND_KEY,
    SEARCH_KEY,
    SUBMITTED_KEY,
    TRIAGE_CHAT_KEY,
    WARNING_KEY,
)

COMMAND_PLACEHOLDER = (
    "Ask LOANA for a group, or find a customer by name or account..."
)

# Words that mean the officer is describing a group, not naming a customer.
COHORT_WORDS = {
    "behind", "arrears", "late", "worse", "improving", "steady", "deteriorating",
    "month", "months", "payment", "payments", "paid", "limit", "utilisation",
    "utilization", "using", "used", "scored", "unscored", "customers", "who",
    "with", "balance", "missed", "over", "under", "all", "top",
}


def _is_account(text: str) -> bool:
    return re.fullmatch(r"[A-Za-z]?-?\d+", text) is not None


def _looks_like_lookup(text: str) -> bool:
    """An account number, or a short phrase with no words that describe a group."""
    if _is_account(text):
        return True
    words = text.lower().split()
    return len(words) <= 3 and not (set(words) & COHORT_WORDS) and not re.search(r"\d", text)


def _keep_command() -> None:
    """A chat input empties on submit; putting the text back lets it be edited."""
    asked = st.session_state[COMMAND_KEY]
    st.session_state[SUBMITTED_KEY] = st.session_state[LAST_COMMAND_KEY] = asked
    st.session_state[COMMAND_KEY] = asked


def render(officer_email: str) -> None:
    """One box: a name or account finds the customer, anything else goes to Loana."""
    # Inside a container, so the chat input sits here rather than pinned to the foot.
    # Streamlit drops the widget's state on other pages, so the text is put back.
    if COMMAND_KEY not in st.session_state and st.session_state.get(LAST_COMMAND_KEY):
        st.session_state[COMMAND_KEY] = st.session_state[LAST_COMMAND_KEY]
    with st.container(key="officer_command_bar"):
        st.chat_input(COMMAND_PLACEHOLDER, key=COMMAND_KEY, on_submit=_keep_command)
    asked = st.session_state.pop(SUBMITTED_KEY, None)
    if asked and asked.strip():
        _handle(asked.strip(), officer_email)
    _warning()
    _search_results()


def _handle(asked: str, officer_email: str) -> None:
    st.session_state.pop(WARNING_KEY, None)
    if _looks_like_lookup(asked):
        try:
            matches = api.search_customers(asked)
        except api.ServiceUnavailable as exception:
            guard(exception)
            return
        # A name nobody has goes on to Loana; an account number nobody has is a miss.
        if matches or _is_account(asked):
            st.session_state[SEARCH_KEY] = asked
            if not matches:
                st.session_state[WARNING_KEY] = f"No customer matches “{asked}”."
            return
    st.session_state.pop(SEARCH_KEY, None)
    _ask_loana(asked, officer_email)


def _ask_loana(asked: str, officer_email: str) -> None:
    """Loana only fills a filter: the worklist is her answer, and the one thing
    said back is a warning when the result may not be what was asked."""
    messages = st.session_state.setdefault(TRIAGE_CHAT_KEY, [])
    sent = [*messages, {"role": "user", "content": asked}]
    with st.spinner("LOANA is reading the worklist..."):
        try:
            turn = api.triage(
                sent, asked_by=officer_email,
                current_filter=st.session_state.get(COHORT_FILTER_KEY) or None,
            )
        except api.ServiceUnavailable:
            st.session_state[WARNING_KEY] = "LOANA is not connected. The list is unchanged."
            return

    cohort = turn.get("cohort")
    if cohort:
        worklist.show_cohort(cohort, turn["filter"])
    if turn.get("note"):
        st.session_state[WARNING_KEY] = turn["note"]
    # Kept for the model, which reads the conversation so far; never drawn.
    messages.append({"role": "user", "content": asked})
    messages.append({"role": "assistant", "content": turn["reply"]})


def _warning() -> None:
    if st.session_state.get(WARNING_KEY):
        st.warning(markdown_safe(st.session_state[WARNING_KEY]))


def _search_results() -> None:
    """Matches as buttons. Nothing opens until one is clicked, even a lone match."""
    typed = st.session_state.get(SEARCH_KEY)
    if not typed:
        return
    try:
        matches = api.search_customers(typed)
    except api.ServiceUnavailable as exception:
        guard(exception)
        return
    with st.container(horizontal=True, key="officer_matches"):
        for match in matches:
            st.button(
                f"{state.match_label(match)} →", key=f"officer_pick_{match['customer_id']}",
                on_click=state.select, args=(match["customer_id"],),
            )
