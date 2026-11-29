"""Joins the per-area stylesheets into one and injects it.

All of them load at startup, before any view's own sheet in ui/, because those
override these rules by coming later.
"""
from pathlib import Path

import streamlit as st

from theme.palette import css_variables

# Cascade order. base.css stays first (it holds the font @import), and widgets.css
# follows the feature sheets so its rules win equal-specificity ties.
SHEETS = ("base", "loana", "cardholder", "review", "widgets", "officer")


def _stylesheet() -> str:
    folder = Path(__file__).parent
    css = "\n".join((folder / f"{name}.css").read_text(encoding="utf-8") for name in SHEETS)
    # The variables go last: an @import is ignored once any rule precedes it.
    return f"<style>\n{css}\n{css_variables()}\n</style>"


def apply() -> None:
    """Inject the stylesheet. Call once, immediately after set_page_config."""
    st.markdown(_stylesheet(), unsafe_allow_html=True)
