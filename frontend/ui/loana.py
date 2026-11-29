"""Loana AI as a floating widget shared by the officer and cardholder screens.

Closed, it is a round avatar bubble in the bottom-right corner and the page uses the
full width. Open, it is a fixed chat card over the same corner. Both roles go through
`dock()`, so the assistant looks the same to a loan officer and to a customer. The
look is in theme/loana.css, keyed on the `*_KEY` constants.
"""
import base64
import json
from collections.abc import Callable
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

AVATAR = Path(__file__).resolve().parent.parent / "assets" / "loana.png"
RESIZE_SCRIPT = Path(__file__).with_name("loana_resize.js")

# Streamlit turns a container key into the class `st-key-<key>`; theme/loana.css styles it.
PANEL_KEY = "loana_panel"
CHAT_KEY = "loana_chat"
LAUNCH_KEY = "loana_launch"
CLOSE_KEY = "loana_close"
RESIZE_KEY = "loana_resize"
OPEN_STATE = "loana_open"
# A question another page asked on the user's behalf, sent on the chat's next draw.
PENDING_STATE = "loana_pending"

# Only the fallback: theme/loana.css makes the chat fill whatever the card has left.
CHAT_HEIGHT = 520


def no_header() -> None:
    """Default for views drawn without a page header (tests)."""


def is_open() -> bool:
    return bool(st.session_state.get(OPEN_STATE, False))


def _set_open(value: bool) -> None:
    st.session_state[OPEN_STATE] = value


def ask(question: str) -> None:
    """Open the chat with `question` already sent. Use as a button callback."""
    st.session_state[OPEN_STATE] = True
    st.session_state[PENDING_STATE] = question


def take_pending() -> str | None:
    return st.session_state.pop(PENDING_STATE, None)


@lru_cache(maxsize=1)
def _avatar_uri() -> str:
    return "data:image/png;base64," + base64.b64encode(AVATAR.read_bytes()).decode("ascii")


def dock(draw: Callable[[], None]) -> None:
    """Draw the bubble, or the chat card with `draw()` inside it when it is open."""
    if is_open():
        with panel():
            draw()
    else:
        _bubble()


def _bubble() -> None:
    with st.container(key=LAUNCH_KEY):
        # The image is a CSS background so the button stays a real, clickable button.
        st.markdown(
            f'<style>.st-key-{LAUNCH_KEY} button{{background-image:url("{_avatar_uri()}")}}</style>',
            unsafe_allow_html=True,
        )
        st.button(
            "Chat with Loana AI",
            key=f"{LAUNCH_KEY}_button",
            help="Ask Loana AI about this account",
            on_click=_set_open,
            args=(True,),
        )


@contextmanager
def panel():
    """Loana's card: the close button and header, then whatever chat is drawn inside."""
    with st.container(key=PANEL_KEY):
        st.button(
            "✕",
            key=CLOSE_KEY,
            help="Close chat",
            on_click=_set_open,
            args=(False,),
        )
        _resize_handle()
        header()
        yield


def _resize_handle() -> None:
    """The arrow in the card's top-left corner, and the script that makes it drag."""
    # Added to the parent page once: a listener owned by the iframe dies with it.
    script = json.dumps(RESIZE_SCRIPT.read_text(encoding="utf-8"))
    with st.container(key=RESIZE_KEY):
        st.markdown(
            '<div class="loana-resize" title="Drag to resize, double-click to reset" aria-label="Resize"></div>',
            unsafe_allow_html=True,
        )
        components.html(
            "<script>const d=window.parent.document;"
            "if(!d.getElementById('loana-resize-js')){"
            "const s=d.createElement('script');s.id='loana-resize-js';"
            f"s.textContent={script};d.head.appendChild(s);}}</script>",
            height=0,
        )


def header(subtitle: str = "Financial Health Copilot") -> None:
    """Loana's avatar, name and role line."""
    st.markdown(
        f'<div class="loana-head"><img src="{_avatar_uri()}" alt="Loana AI">'
        f'<div><div class="loana-name">LOANA AI</div>'
        f'<div class="loana-sub">{subtitle}</div></div></div>',
        unsafe_allow_html=True,
    )


def chat_area():
    """The scrolling message list. Draw presets and the input below it, not in it."""
    return st.container(height=CHAT_HEIGHT, key=CHAT_KEY)
