"""The account dashboard and the Risk Prediction page: banner, figures, history."""
from html import escape

import streamlit as st

import api
from theme import stylesheet
from ui import insights
from ui.formatting import format_time, money, money_or_none
from views import prediction

PREDICT_PROBLEM_KEY = "predict_problem"

CONSENT = """
Your account is checked each month using your billing and repayment history for
the last six months.

The check never uses your sex, age, education or marital status. Those are
excluded from the model entirely, and are kept only so the bank can test the
system for fairness.

No decision about your account is made automatically. A member of staff reviews
anything that needs action, and you can ask for a human review of any decision.
"""

# Months behind at which an account is past "early warning" and into recovery.
SERIOUSLY_BEHIND_MONTHS = 3

# Payments under this share of what was billed are not keeping pace with the bills.
LOW_REPAYMENT_SHARE = 0.5


def render(account: dict) -> None:
    """The account itself: the banner, the figures, the history and what to do about it."""
    stylesheet("dashboard.css")
    needs_attention = account["needs_attention"]
    _officer_decision(account.get("officer_decision"))
    _banner(account)

    _account(account)
    insights.render(account["history"], account["credit_limit"])
    _ask_loana(needs_attention)
    _consent()


def render_unpredicted(token: str, customer_id: str, account: dict) -> None:
    """Figures and history only; no band until a prediction is run."""
    stylesheet("dashboard.css")
    _officer_decision(account.get("officer_decision"))
    _account(account)
    insights.render(account["history"], account["credit_limit"])


def render_prediction(token: str, customer_id: str, account: dict) -> None:
    """The Risk Prediction page: the band and the reasons, never the probability."""
    stylesheet("dashboard.css")
    _officer_decision(account.get("officer_decision"))
    prediction.cardholder_page(
        account, on_predict=lambda: _predict(token, customer_id),
        problem=st.session_state.pop(PREDICT_PROBLEM_KEY, None),
    )


def _predict(token: str, customer_id: str) -> None:
    try:
        api.request_prediction(customer_id, token)
    except api.ServiceUnavailable as exception:
        st.session_state[PREDICT_PROBLEM_KEY] = str(exception)


def _officer_decision(decision: dict | None) -> None:
    """Who set the account's risk level, when an officer has."""
    if not decision:
        return
    when = escape(format_time(decision["decided_at"]))
    st.markdown(
        '<div class="account-alert account-alert--good">'
        '<div class="account-alert-title">Reviewed by a loan officer</div>'
        f'<p>Loan officer <b>{escape(decision["officer_name"])}</b> reviewed your account on '
        f'{when} and decided you belong to <b>{escape(decision["risk_band"])} risk</b>.</p></div>',
        unsafe_allow_html=True,
    )


def banner_copy(account: dict) -> tuple[str, str, str]:
    """(tone, title, body) for the status callout, worded to match the account's own record.

    The model's flag says whether to warn; the history says how. An account behind
    every month is told so plainly, not given an "early heads-up".
    """
    history = account.get("history") or []
    behind = account["months_in_arrears"]
    latest = history[0]["payment_status"] if history else 0
    billed = sum(month["bill_amount"] for month in history)
    paid = sum(month["amount_paid"] for month in history)
    share = paid / billed if billed > 0 else None
    window = f"{behind} of the last {len(history) or 6} months"

    if not account["needs_attention"]:
        if behind == 0:
            return "good", "Your account looks on track", (
                "Nothing in your recent repayment history suggests you will have "
                "difficulty with your next payment."
            )
        return "good", "Your account is on track", (
            f"You were behind in {window}, but your recent payments suggest you "
            "should manage your next one. Staying up to date keeps it that way."
        )

    tone = "high" if account["risk_band"] == "High" else "medium"
    if behind >= SERIOUSLY_BEHIND_MONTHS or latest >= SERIOUSLY_BEHIND_MONTHS:
        overdue = (
            f" Your latest payment is {latest} months overdue." if latest > 1 else ""
        )
        shortfall = (
            f" Over that time your payments covered {share:.0%} of what was billed, "
            "so the balance has kept growing."
            if share is not None and share < LOW_REPAYMENT_SHARE else ""
        )
        return tone, "Your account is seriously behind", (
            f"Your account has been behind on payments in {window}.{overdue}{shortfall} "
            "This is not a decision. "
            "Requesting a review lets a loan officer discuss a repayment plan with you."
        )
    if behind > 0:
        return tone, "Your account has started to fall behind", (
            f"You were behind on payments in {window}. Catching up before the next "
            "statement is the most effective step, and it is still within reach. "
            "This is not a decision."
        )
    return tone, "Your next payment may be at risk", (
        "Your payments are up to date, but how your balance and payments have moved "
        "over the last six months suggests your next payment could be difficult. "
        "This is not a decision, just an early heads-up while there is still time to act."
    )


def _banner(account: dict) -> None:
    """Status callout: rose for a flagged high band, amber for other flags, mint otherwise."""
    tone, title, body = banner_copy(account)
    st.markdown(
        f'<div class="account-alert account-alert--{tone}">'
        f'<div class="account-alert-title">{title}</div><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


def _account(account: dict) -> None:
    for column, (label, value) in zip(
        st.columns(4),
        [
            ("Credit limit", money(account['credit_limit'])),
            ("Latest statement balance", money(account['current_balance'])),
            ("Last payment", money_or_none(account['last_payment'])),
            ("Months behind", f"{account['months_in_arrears']} of 6"),
        ],
    ):
        column.metric(label, value)


def _ask_loana(needs_attention: bool) -> None:
    """Why, and what would help, are answered in the chat rather than written out here."""
    question = (
        "what would help most this month" if needs_attention else "what keeps it on track"
    )
    st.markdown(
        f'<div class="loana-hint">Want to know why, or {question}? '
        "<b>Ask Loana</b> in the corner. She explains it with your own figures.</div>",
        unsafe_allow_html=True,
    )


def _consent() -> None:
    with st.expander("How this check works, and your rights"):
        st.markdown(CONSENT)
        st.checkbox("Send me an early warning if my account looks at risk", value=True)
        st.caption("Preference not yet saved.")
