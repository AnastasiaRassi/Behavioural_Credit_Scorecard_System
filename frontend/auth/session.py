"""The signed-in session: the token plus who the API says the caller is.

Signing in exchanges a password for a signed token, and the role comes back from
the account, so which screens open is decided by the database, not the page.
"""
from collections.abc import Callable

import streamlit as st

import api
from auth import browser
from ui import nav, profile
from views import sign_in

SESSION_KEY = "session" #dict key storing the session in st.session_state
CLEAR_COOKIE_KEY = "clear_session_cookie" # true during user log out
RESTORE_TRIED_KEY = "session_restore_tried" # true after attempting to restore a session
JUST_SIGNED_IN_KEY = "just_signed_in" # true during user sign in


def current_session(on_restore: Callable[[dict], None]) -> dict | None:
    """The session for this run, restored from the tab's token after a reload.

    None means nobody is signed in. `on_restore` runs once when a reload brings
    a session back, so the caller can reopen the page it was on.
    """
    session = st.session_state.get(SESSION_KEY)
    handing_over = False

    # if session is none and the user has just logged out (CLEAR_COOKIE_KEY true), clear the token cookie
    if session is None and st.session_state.pop(CLEAR_COOKIE_KEY, False):
        browser.clear_token()
    elif session is None and not st.session_state.get(RESTORE_TRIED_KEY):
        # Once per page load: the cookie is frozen at load, so a later rerun
        # would "restore" the account that just signed out.
        st.session_state[RESTORE_TRIED_KEY] = True
        session, offered = _restore()
        if session is not None:
            st.session_state[SESSION_KEY] = session
            on_restore(session)
        elif offered:
            browser.clear_token()  # stale token: drop it so we don't reload forever
        else:
            browser.hand_over_token()
            handing_over = True

    if session is None:
        # Keep the address through the hand-over reload so on_restore can reopen it.
        if not handing_over:
            st.query_params.clear()
        return None

    if st.session_state.pop(JUST_SIGNED_IN_KEY, False):
        # Streamlit otherwise leaves the old form drawn over the next screen; the
        # fresh page restores the session from the cookie.
        browser.store_token(session["token"], reload=True)
        st.stop()

    browser.store_token(session["token"])
    return session


def _restore() -> tuple[dict | None, bool]:
    """Re-validate the handed-over token; the bool says whether one was offered."""
    token = browser.handed_over_token()
    if not token:
        return None, False
    try:
        return api.resume(token), True
    except api.ServiceUnavailable:
        return None, True


def attempt(email: str, password: str) -> tuple[str, str] | None:
    """Try the credentials, keeping a session only if the API accepted them.

    Returns rather than draws: the sign-in screen decides where the message goes
    and which field to outline. None means it worked and the page reloads.
    """
    if not email.strip():
        return "email", sign_in.EMPTY_EMAIL
    if not password:
        return "password", sign_in.EMPTY_PASSWORD

    try:
        st.session_state[SESSION_KEY] = api.sign_in(email.strip(), password)
    except api.SignInRejected:
        return "both", sign_in.REJECTED
    except api.ServiceUnavailable as exception:
        # str() is the one sentence meant for a person; details are in the log.
        return "", str(exception)

    st.session_state[JUST_SIGNED_IN_KEY] = True
    st.rerun()
    return None


def sign_out() -> None:
    # The token is the whole session, so dropping it is the sign-out. Cached
    # reads go with it: they were fetched for this caller.
    st.session_state.pop(SESSION_KEY, None)
    st.session_state[CLEAR_COOKIE_KEY] = True
    for key in (profile.PROFILE_OPEN_KEY, nav.VIEW_KEY, nav.DRAWER_KEY):
        st.session_state.pop(key, None)
    st.cache_data.clear()
