"""Where the session token lives in the browser: this tab's sessionStorage.

sessionStorage keeps tabs separate, but the server cannot read it. On a fresh
page the token crosses over in a 30-second cookie, which the server reads once.
"""
import json

import streamlit as st
import streamlit.components.v1 as components

COOKIE = "ct_session"


def _run(js: str) -> None:
    components.html(f"<script>{js}</script>", height=0)


def store_token(token: str, reload: bool = False) -> None:
    then = "p.location.reload();" if reload else ""
    _run(
        "const p=window.parent;"
        f"p.sessionStorage.setItem('{COOKIE}',{json.dumps(token)});"
        f"p.document.cookie='{COOKIE}=; path=/; max-age=0';{then}"
    )


def clear_token() -> None:
    _run(
        "const p=window.parent;p.sessionStorage.removeItem('" + COOKIE + "');"
        f"p.document.cookie='{COOKIE}=; path=/; max-age=0';"
    )


def hand_over_token() -> None:
    """Fresh page: pass this tab's token to the server via a 30s cookie, then reload."""
    _run(
        "const p=window.parent;"
        f"const t=p.sessionStorage.getItem('{COOKIE}');"
        f"if(t&&!p.document.cookie.includes('{COOKIE}=')){{"
        f"p.document.cookie='{COOKIE}='+t+'; path=/; max-age=30; SameSite=Strict';"
        "p.location.reload();}"
    )


def handed_over_token() -> str | None:
    # st.context.cookies is frozen at page load, so this only sees the hand-over.
    return st.context.cookies.get(COOKIE)
