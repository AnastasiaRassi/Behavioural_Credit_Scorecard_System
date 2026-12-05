"""One customer's page: the mode switch, the open review, the figures and the history."""
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

import api
from theme import stylesheet
from ui import customer_mode, insights, review
from ui.components import show
from ui.errors import guard
from ui.formatting import markdown_safe, money, money_or_none
from views import prediction
from views.officer import state
from views.officer.state import UNREAD_CAP


def render(customer_id: str, officer_email: str, token: str) -> bool:
    """The header with the mode switch, then the mode the officer picked.

    False when Loana should stay away: the blank page before a prediction.
    """
    try:
        detail = api.customer_detail(customer_id)
    except api.ServiceUnavailable as exception:
        guard(exception)
        return False

    segment = detail.get("segment") or {}
    customer_mode.header(
        detail.get("full_name") or f"Customer {detail['account_number']}",
        detail["account_number"], segment.get("name"),
    )
    with customer_mode.panel():
        # The cardholder overview's metric tiles and type, on both modes.
        stylesheet("dashboard.css")
        if customer_mode.current() == customer_mode.RISK:
            prediction.officer_page(detail, officer_email)
            return detail.get("latest_prediction") is not None
        _overview(detail, token)
    return True


def _overview(detail: dict, token: str) -> None:
    """Six months of bills against payments, and the account summary."""
    request = state.open_request_for(detail["customer_id"])
    if request:
        _unread_alert(request)
        _plan(detail, token)
    _figures(detail)
    st.divider()
    _history(detail)


def _unread_alert(request: dict) -> None:
    """The customer is waiting: say so above everything else on their record."""
    unread = request["unread"]
    waited = review.waiting_text(request["requested_at"], datetime.now(timezone.utc))
    show(
        f'<div class="inbox-alert"><span class="inbox-badge">'
        f"{review.capped(unread, UNREAD_CAP)}</span>"
        f"<div><b>🔔 {unread} unanswered request{'' if unread == 1 else 's'} from this "
        f"customer</b> · waiting {waited}. Issue a decision from their review in "
        "Officer reviews.</div></div>"
    )


def _plan(detail: dict, token: str) -> None:
    """What would move the rating, in the words the customer is shown."""
    st.markdown("**What would change the rating**")

    try:
        plan = api.recourse(detail["customer_id"], token)
    except api.ServiceUnavailable:
        # The rest of the review stands without it.
        st.caption("The search for what would change the rating could not be reached.")
        return

    if plan["steps"]:
        st.markdown(f"To move to {plan['target_band'].lower()} risk:")
        for step in plan["steps"]:
            st.markdown(f"- {markdown_safe(step['description'])}")
        if plan["reachable"]:
            st.caption(plan["note"])
        else:
            st.caption(
                f"{plan['note']} Each one still helps, and support can look at "
                "options this account cannot reach on its own."
            )
    else:
        st.caption(plan["note"])

    unchangeable = review.unchangeable_reason(detail["reasons"], set(review.ACTIONABLE))
    if unchangeable:
        st.info(
            f"The model's strongest reason for the risk, \"{unchangeable.lower()}\", "
            "is not something the customer can change directly."
        )


def _figures(detail: dict) -> None:
    highlights = detail["highlights"]
    utilisation = highlights.get("utilisation_now")
    for column, (label, value, explanation) in zip(
        st.columns(5),
        [
            ("Credit limit", money(detail['credit_limit']), "The agreed limit."),
            ("Balance", money(detail['current_balance']), "Owed this month."),
            ("Last payment", money_or_none(detail['last_payment']), "Most recent payment."),
            (
                "Utilisation",
                f"{utilisation:.0%}" if utilisation is not None else "-",
                "Balance as a share of the limit.",
            ),
            (
                "In arrears",
                f"{detail['months_in_arrears']} of 6",
                "Months behind in the last six.",
            ),
        ],
    ):
        column.metric(label, value, help=explanation)

    st.markdown(" &nbsp;·&nbsp; ".join(_notes(highlights)))


def _notes(highlights: dict) -> list[str]:
    """The short reads an officer wants before looking at anything else."""
    notes = []

    trajectory = highlights.get("trajectory")
    if trajectory:
        notes.append(f"Repayment behaviour is **{trajectory}**")

    missed = highlights.get("months_with_no_payment")
    if missed:
        notes.append(f"**{missed}** of five months with no payment")

    since = highlights.get("months_since_full_payment")
    notes.append(
        f"Last paid in full **{since} months ago**" if since is not None
        else "**Never** paid in full in the observed window"
    )
    return notes


def _history(detail: dict) -> None:
    insights.render(detail["history"], detail["credit_limit"], "Account health")

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Month": entry["label"],
                    "Repayment status": entry["payment_status_reading"],
                    "Bill": money(entry['bill_amount']),
                    # The payment settles the month before's bill, not this row's.
                    "Paid toward previous bill": money(entry['amount_paid']),
                    "Utilisation": (
                        f"{entry['utilisation']:.0%}"
                        if entry.get("utilisation") is not None else "-"
                    ),
                }
                for entry in detail["history"]
            ]
        ),
        hide_index=True, width="stretch",
    )
