"""CrediTrait · an explainable, fair credit decision system.

Run the API first, then this, both from the repo root:

    cd backend && uvicorn app.main:app --port 8014
    streamlit run frontend/app.py

The frontend reads nothing from disk. Every screen is served by the API, which
decides what each role is sent rather than trusting the page not to draw it.
This module only wires the pieces: the session (auth/), the URL (ui/location.py),
the banner (ui/banner.py), and one screen per role (views/).
"""
import sys
from pathlib import Path

import streamlit as st

# Allow `import api` and `import views.*` when Streamlit runs this by path.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import theme  # noqa: E402
from auth.session import attempt, current_session, sign_out  # noqa: E402
from logging_config import configure_logging  # noqa: E402
from ui import banner, location, nav, profile, report  # noqa: E402
from theme import stylesheet  # noqa: E402
from views import cardholder, engineer, officer, sign_in  # noqa: E402

# Each takes the session and a `header` that draws the banner: the officer and
# cardholder screens place it themselves so Loana's card can start at the top.
SCREENS = {
    "officer": officer.screen,
    "engineer": engineer.screen,
    "cardholder": cardholder.screen,
}


def main() -> None:
    session = current_session(on_restore=location.seed)
    if session is None:
        sign_in.render(attempt)
        return

    location.sync(session)
    stylesheet("backdrop.css")

    def header() -> None:
        banner.render(session, sign_out)

    back = "Back to Dashboard" if session["role"] == "cardholder" else "Back"
    if profile.is_open():
        header()
        nav.back_button(back)
        profile.render_page(session, banner.role_label(session["role"]))
    elif nav.current() == nav.REPORT:
        header()
        nav.back_button(back)
        report.render_page(session)
    else:
        SCREENS.get(session["role"], cardholder.screen)(session, header)


st.set_page_config(
    page_title="CrediTrait · Explainable Credit Decisions",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

configure_logging()
theme.apply()
main()
