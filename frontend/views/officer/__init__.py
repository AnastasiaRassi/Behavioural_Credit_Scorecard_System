"""Loan officer view: search, review requests, and a worklist Loana helps fill.

CrediTrait is a behavioural scorecard for existing customers. It raises an early
warning; it does not approve or deny anyone. A customer who thinks the rating is
wrong can ask for a human review, and the officer decides whether it should stand.

Two states on one page, no tabs. With nobody selected it is a landing page
(landing.py): Loana's greeting, count tiles for the main groups, one command bar
(command.py) that either finds a customer or asks Loana for a cohort, and the
worklist (worklist.py), already filled. The officer ticks customers and runs
"predict selected"; no score is shown until someone runs one. Once the officer
picks a customer, the page becomes that customer's page at full width
(customer.py), with Loana AI as a floating chat about that customer (assistant.py).
Review requests and the conversation with the cardholder are reviews.py and
conversation.py; session keys and navigation shared by all of them are state.py.

Nothing opens by itself: the selected customer (`officer_customer_id`) is only ever
set by a click, and is deliberately not mirrored in or read from the URL, so a
stale link cannot open a customer the officer never chose.

Search is a way in, not a leaderboard: the actions on offer are account
management, which starts from a customer rather than a ranking. Demographics never
appear. They are dropped before scoring (conventions §10) and putting them beside
a score would invite the discrimination the audit rules out.
"""
from collections.abc import Callable

import streamlit as st

from ui import loana, nav, review
from views.officer import assistant, conversation, customer, landing, reviews, state
from views.officer.state import CONVERSATION_KEY, CUSTOMER_KEY


def screen(session: dict, header: Callable[[], None]) -> None:
    # The acting officer is whoever signed in, not a choice on the page: a
    # decision records who took it, and that must not be selectable.
    render(session["email"], session["token"], header, officer_name=session["display_name"])


def render(
    officer_email: str, token: str, header: Callable[[], None] = loana.no_header,
    officer_name: str = "",
) -> None:
    """`header` draws the page bar: full width on the landing, in the main column after."""
    state.keep_widget_state()

    header()
    customer_id = st.session_state.get(CUSTOMER_KEY)
    view = nav.current()
    if view == nav.CUSTOMER and customer_id:
        if customer.render(customer_id, officer_email, token):
            loana.dock(lambda: assistant.render(customer_id))
    elif view == nav.CONVERSATION and st.session_state.get(CONVERSATION_KEY):
        conversation_id = st.session_state[CONVERSATION_KEY]
        conversation.render(conversation_id, officer_email)
        loana.dock(lambda: assistant.render(conversation_id))
    elif view == nav.CHAT:
        reviews.render(state.all_requests(), officer_email)
    else:
        landing.render(officer_email, officer_name)


def close_customer() -> None:
    """Drop the opened customer from the drawer; leave their page if it is showing."""
    if nav.current() == nav.CUSTOMER:
        st.session_state[nav.VIEW_KEY] = nav.DASHBOARD
    st.session_state[CUSTOMER_KEY] = None


def close_conversation() -> None:
    """Drop the opened review from the drawer; back to Officer reviews if it is showing."""
    if nav.current() == nav.CONVERSATION:
        st.session_state[nav.VIEW_KEY] = nav.CHAT
    st.session_state[CONVERSATION_KEY] = None


def conversation_label() -> str | None:
    """The opened conversation's customer name for the drawer, or None."""
    return state.name_of(st.session_state.get(CONVERSATION_KEY))


def waiting_count() -> int:
    """Customers waiting for a decision: the red bubble beside Officer reviews in the drawer."""
    return len(review.conversations(state.all_requests()))


def customer_label() -> str | None:
    """The opened customer's name for the drawer, or None when nobody is open."""
    return state.name_of(st.session_state.get(CUSTOMER_KEY))
