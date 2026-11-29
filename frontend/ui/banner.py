"""The fixed bar on every signed-in screen: logo, page name, menu and sign-out."""
import base64
from collections.abc import Callable
from pathlib import Path

import streamlit as st

from ui import drawer, nav, profile
from ui.components import stylesheet
from views import officer

ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "credit-logo-icon-transparent.png"

ROLE_LABELS = {
    "officer": "Loan officer",
    "engineer": "ML engineer",
    "cardholder": "Cardholder",
}


def role_label(role: str) -> str:
    return ROLE_LABELS.get(role, role)


@st.cache_resource
def _logo_html() -> str:
    """Read once per process."""
    icon = base64.b64encode(ICON_PATH.read_bytes()).decode("ascii")
    return (
        f'<div class="ct-banner"><img src="data:image/png;base64,{icon}" alt="CrediTrait">'
        "<span>Explainable Credit Decisioning</span></div>"
    )


def _crumb(session: dict) -> str:
    """The page name shown at the banner's right."""
    if session["role"] == "officer":
        return nav.OFFICER_TITLES.get(nav.current(), "")
    if profile.is_open() or nav.current() == nav.REPORT or session["role"] == "cardholder":
        return nav.TITLES.get(nav.current(), "")
    return "Model monitoring"


def _nav_items(session: dict) -> tuple[nav.Item, ...]:
    if session["role"] == "officer":
        return nav.OFFICER_ITEMS
    if session["role"] == "cardholder" and session["customer_id"] is not None:
        return nav.ACCOUNT_ITEMS
    return ()


def render(session: dict, on_sign_out: Callable[[], None]) -> None:
    stylesheet("banner.css")
    st.markdown(_logo_html(), unsafe_allow_html=True)
    crumb = _crumb(session)
    if crumb:
        st.markdown(f'<div class="ct-crumb">{crumb}</div>', unsafe_allow_html=True)

    is_officer = session["role"] == "officer"
    # Pinned into the banner's right side by .st-key-top_actions in banner.css.
    with st.container(key="top_actions"):
        drawer.render(
            session["display_name"], role_label(session["role"]), on_sign_out,
            items=_nav_items(session),
            customer_label=officer.customer_label() if is_officer else None,
            on_close_customer=officer.close_customer,
            messages_badge=officer.waiting_count() if is_officer else 0,
            conversation_label=officer.conversation_label() if is_officer else None,
            on_close_conversation=officer.close_conversation,
        )
