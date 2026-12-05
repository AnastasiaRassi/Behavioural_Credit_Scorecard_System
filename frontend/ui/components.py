"""HTML helpers shared by the signed-in screens, and how they show a failed call.

Markup is kept to one line: Streamlit renders through Markdown, and an
indented line after a blank one becomes a code fence.
"""
import streamlit as st

from api import ServiceUnavailable


def flatten(markup: str) -> str:
    """One line, no indentation, so Markdown leaves the HTML alone."""
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def show(markup: str) -> None:
    """Draw an HTML snippet as raw HTML rather than Markdown text."""
    st.markdown(markup, unsafe_allow_html=True)


def guard(exception: ServiceUnavailable) -> None:
    """Show a failure the user can act on, then stop the script."""
    st.error(str(exception))
    st.stop()
