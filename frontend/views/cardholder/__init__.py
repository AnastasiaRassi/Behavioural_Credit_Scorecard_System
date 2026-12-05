"""Cardholder view: an early warning the customer can act on.

Shows no probability and no threshold, because the API does not send them. That
enforcement is the backend's (`worklist.cardholder_view`), not this screen's: a
page that merely declined to draw the number would still have received it. The
same holds for *whose* account this is: the screen is handed a session token and
a customer id, and the API refuses the pairing unless the signed-in caller is
that cardholder or a member of staff.

Telling someone they are predicted to default is distressing, can be
self-fulfilling, and commits the lender to specific reasons the moment it acts.
Pre-delinquency contact is framed as assistance.

The page stays visual: the figures and the bill-against-payment timeline
(dashboard.py), and the human review request page (human_review.py). Reasons and
what would help are Loana's to explain, on request, in a floating chat in the
corner (assistant.py). Loana's wording and the repayment history it draws on come
from the API.
"""
from collections.abc import Callable

import streamlit as st

import api
from ui import loana, nav, transactions
from ui.components import guard
from views.cardholder import assistant, dashboard, human_review

NOT_SCORED = (
    "Your account does not have six full months of history yet, so it cannot be "
    "scored and there is no dashboard to show."
)


def screen(session: dict, header: Callable[[], None]) -> None:
    if session["customer_id"] is None:
        header()
        st.subheader("Your account")
        st.info(
            "This account is not registered against a customer yet, so there is "
            "no scored account to show. Link it with: "
            "`cd backend && python -m app.db.seed`"
        )
        return
    if nav.current() == nav.TRANSACTIONS:
        header()
        transactions.render_page(session, session["customer_id"])
        return
    render(session["token"], session["customer_id"], header)


def render(
    token: str, customer_id: str, header: Callable[[], None] = loana.no_header
) -> None:
    """`header` draws the page bar at the top of the main column."""
    try:
        account = api.cardholder(customer_id, token)
    except api.ServiceUnavailable as exception:
        header()
        if exception.code == "RESOURCE_NOT_FOUND":
            # Every stored customer is scorable; only one without six full months lands here.
            st.info(NOT_SCORED)
            st.stop()
        guard(exception)
        return

    header()
    if nav.current() == nav.CHAT:
        human_review.render(token, customer_id)
        return
    if nav.current() == nav.PREDICTION:
        dashboard.render_prediction(token, customer_id, account)
        # Before a run the page holds the button alone.
        if account.get("predicted", True):
            loana.dock(lambda: assistant.render(token, customer_id))
        return
    if not account.get("predicted", True):
        dashboard.render_unpredicted(token, customer_id, account)
    else:
        dashboard.render(account)
    loana.dock(lambda: assistant.render(token, customer_id))
