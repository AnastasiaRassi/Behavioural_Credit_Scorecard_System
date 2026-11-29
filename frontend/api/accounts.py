"""Signing in, the caller's own profile, and the role and user directories."""
import streamlit as st

from .client import get, request
from .exceptions import ServiceUnavailable, SignInRejected


def sign_in(email: str, password: str) -> dict:
    """Exchange credentials for a session: the token, and who the caller is.

    Never cached. A sign-in is not a read, and caching one would hold a
    credential answer longer than the attempt it belongs to.
    """
    try:
        return request("/session", payload={"email": email, "password": password})
    except ServiceUnavailable as exception:
        if exception.status == 401:
            raise SignInRejected("Email or password is incorrect") from exception
        raise


def resume(token: str) -> dict | None:
    """Rebuild a session from a stored token, or None if the API no longer accepts it."""
    try:
        account = request("/session", token=token)
    except ServiceUnavailable as exception:
        if exception.status == 401:
            return None
        raise
    return {**account, "token": token}


def edit_profile(token: str, changes: dict) -> dict:
    """Save the caller's own name and details; returns the refreshed account."""
    return request("/session/profile", payload=changes, method="PATCH", token=token)


@st.cache_data(ttl=60, show_spinner=False)
def roles() -> list[dict]:
    return get("/roles")


@st.cache_data(ttl=60, show_spinner=False)
def users(role: str | None = None) -> list[dict]:
    return get("/users", role=role)
