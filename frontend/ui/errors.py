"""How a screen shows a failed service call."""
import streamlit as st

from api import ServiceUnavailable


def guard(exception: ServiceUnavailable) -> None:
    """Show a failure the user can act on, then stop the script."""
    st.error(str(exception))
    st.stop()
