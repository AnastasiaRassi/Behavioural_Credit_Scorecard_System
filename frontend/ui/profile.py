"""The profile page, opened from the nav drawer."""
import html

import streamlit as st

import api
from theme import stylesheet

PROFILE_OPEN_KEY = "profile_open"

# Hardcoded for the demo UI: one bank and one officer for every cardholder.
BANK_NAME = "Cedar Crest Bank"
LOAN_OFFICER = "Rana Haddad"

# The dataset codebook's codes (education and marriage are folded to these at ingest).
SEX = {1: "Male", 2: "Female"}
EDUCATION = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MARRIAGE = {1: "Married", 2: "Single", 3: "Other"}

def initials(display_name: str) -> str:
    """First letters of the first and last name: "Omar Fares" -> "OF"."""
    words = display_name.split()
    if not words:
        return "?"
    return (words[0][0] + (words[-1][0] if len(words) > 1 else "")).upper()


def is_open() -> bool:
    return bool(st.session_state.get(PROFILE_OPEN_KEY))


def set_open(value: bool) -> None:
    st.session_state[PROFILE_OPEN_KEY] = value


def render_page(session: dict, role_label: str) -> None:
    """Who is signed in, and a place for preferences."""
    stylesheet("profile.css")
    st.markdown('<div class="page-title">Your profile</div>', unsafe_allow_html=True)

    first, _, last = session["display_name"].strip().partition(" ")
    fields = [("Email", session["email"])]
    if session.get("account_number"):
        fields = [
            ("Customer ID", session["account_number"]),
            ("First name", first),
            ("Last name", last or None),
            *fields,
            ("Age", session.get("age_years")),
            ("Gender", SEX.get(session.get("sex"))),
            ("Education", EDUCATION.get(session.get("education"))),
            ("Marital status", MARRIAGE.get(session.get("marriage"))),
            ("Bank", BANK_NAME),
            ("Loan officer", LOAN_OFFICER),
        ]
    tiles = "".join(
        f'<div class="ct-stat"><div class="ct-stat-label">{html.escape(label)}</div>'
        f'<div class="ct-stat-value">'
        f'{html.escape("-" if value is None else str(value))}</div></div>'
        for label, value in fields
    )
    st.markdown(
        '<div class="ct-card"><div class="ct-card-head">'
        f'<div class="ct-profile-badge ct-badge-lg">{html.escape(initials(session["display_name"]))}</div>'
        f'<div><div class="ct-card-name">{html.escape(session["display_name"])}</div>'
        f'<span class="ct-pill">{html.escape(role_label)}</span></div></div>'
        f'<div class="ct-grid">{tiles}</div></div>',
        unsafe_allow_html=True,
    )
    if session.get("account_number"):
        if st.button("Edit my information", icon=":material/edit:", key="profile_edit"):
            _edit_dialog(session)


def _choice(options: dict, current) -> int:
    codes = list(options)
    return codes.index(current) if current in codes else 0


@st.dialog("Edit my information")
def _edit_dialog(session: dict) -> None:
    st.caption("Name, age and gender are legal details and can't be changed here.")
    education = st.selectbox(
        "Education", list(EDUCATION), _choice(EDUCATION, session.get("education")),
        format_func=EDUCATION.get,
    )
    marriage = st.selectbox(
        "Marital status", list(MARRIAGE), _choice(MARRIAGE, session.get("marriage")),
        format_func=MARRIAGE.get,
    )
    if st.button("Save", type="primary", key="profile_save"):
        try:
            account = api.edit_profile(
                session["token"], {"education": education, "marriage": marriage}
            )
        except api.ServiceUnavailable as exception:
            st.error(str(exception))
            return
        session.update(account)
        st.rerun()
