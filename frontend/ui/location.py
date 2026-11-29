"""The open page mirrored in the URL, so a reload reopens it."""
import streamlit as st

from ui import customer_mode, nav, profile
from views import officer


def seed(session: dict) -> None:
    """After a reload, reopen the page the URL says we were on."""
    params = st.query_params
    if params.get("page") == "profile":
        st.session_state[profile.PROFILE_OPEN_KEY] = True
    elif params.get("page") == nav.REPORT:
        st.session_state[nav.VIEW_KEY] = nav.REPORT
    elif session["role"] == "officer" and params.get("customer"):
        st.session_state[officer.CUSTOMER_KEY] = params["customer"]
        st.session_state[nav.VIEW_KEY] = nav.CUSTOMER
        # ?view=prediction is the old address of the risk page.
        mode = customer_mode.RISK if params.get("view") == nav.PREDICTION else params.get("mode")
        st.session_state[customer_mode.MODE_KEY] = mode or customer_mode.DEFAULT
    elif params.get("view") == nav.CHAT:
        st.session_state[nav.VIEW_KEY] = nav.CHAT
    elif session["role"] == "cardholder" and params.get("view") in (nav.PREDICTION, nav.TRANSACTIONS):
        st.session_state[nav.VIEW_KEY] = params["view"]


def sync(session: dict) -> None:
    """Write the open page into the URL."""
    wanted = {}
    officer_customer = st.session_state.get(officer.CUSTOMER_KEY)
    if profile.is_open():
        wanted["page"] = "profile"
    elif nav.current() == nav.REPORT:
        wanted["page"] = nav.REPORT
    elif nav.current() == nav.CUSTOMER and officer_customer:
        wanted.update(customer=str(officer_customer), mode=customer_mode.current())
    elif nav.current() == nav.PREDICTION and session["role"] == "cardholder":
        wanted["view"] = nav.PREDICTION
    elif nav.current() == nav.TRANSACTIONS and session["role"] == "cardholder":
        wanted["view"] = nav.TRANSACTIONS
    elif nav.current() == nav.CHAT:
        wanted["view"] = nav.CHAT
    if dict(st.query_params) != wanted:
        st.query_params.clear()
        st.query_params.update(wanted)
