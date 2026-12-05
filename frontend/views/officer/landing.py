"""The landing page: Loana's greeting, the group tiles, then the command bar and worklist."""
import time
from collections.abc import Iterator
from datetime import datetime

import streamlit as st

import api
from ui import loana, nav, review
from ui.formatting import markdown_safe
from views.officer import command, state, worklist
from views.officer.state import BRIEFED_KEY, BRIEFING_KEY, COHORT_FILTER_KEY, COHORT_KEY

# Seconds per word when Loana's text types itself out.
TYPING_DELAY = 0.025


def render(officer_email: str, officer_name: str) -> None:
    """Nobody is open: Loana's pick, the command bar, the filters, then the worklist."""
    requests = state.all_requests()
    try:
        brief = api.briefing()
    except api.ServiceUnavailable:
        brief = None

    _briefing(officer_name, brief)
    _preload(brief)
    _tiles(brief, len(review.conversations(requests)))
    command.render(officer_email)
    worklist.render(officer_email, review.unread_by_customer(requests))


def _preload(brief: dict | None) -> None:
    """Open the worklist on the most urgent group that has anyone in it."""
    if not brief or st.session_state.get(COHORT_KEY):
        return
    first = next((cohort for cohort in brief["cohorts"] if cohort["total"]), None)
    if first:
        worklist.pull_cohort(first["filter"])


def _tiles(brief: dict | None, waiting: int) -> None:
    """One-click groups with their counts, plus the customers waiting for a review."""
    cohorts = brief["cohorts"] if brief else []
    shown = _set_conditions(st.session_state.get(COHORT_FILTER_KEY) or {})
    with st.container(key="officer_tiles"):
        columns = st.columns(len(cohorts) + 1)
        for number, (column, cohort) in enumerate(zip(columns, cohorts)):
            column.button(
                _tile_label(cohort["label"], cohort["total"]), key=f"officer_tile_{number}",
                # Primary marks the group the worklist is showing.
                type="primary" if _set_conditions(cohort["filter"]) == shown else "secondary",
                disabled=not cohort["total"], width="stretch",
                on_click=worklist.pull_cohort, args=(cohort["filter"],),
            )
        columns[-1].button(
            _tile_label("Waiting for a review", waiting), key="officer_tile_waiting",
            width="stretch", on_click=nav.go, args=(nav.CHAT,),
        )


def _tile_label(label: str, count: int) -> str:
    return f":small[{count:,}]  \n{label}"


def _set_conditions(criteria: dict) -> set:
    """The filter's conditions, ignoring their order, the sort and the limit."""
    return {
        (group, condition["column"], condition["op"], condition["value"])
        for group in ("conditions", "either")
        for condition in criteria.get(group) or []
    }


def _greeting(officer_name: str) -> str:
    hour = datetime.now().hour
    part = "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"
    first = officer_name.split()[0] if officer_name.strip() else ""
    return f"Good {part}, {first}." if first else f"Good {part}."


def _typing(text: str) -> Iterator[str]:
    for word in text.split(" "):
        yield word + " "
        time.sleep(TYPING_DELAY)


def _say(text: str, fresh: bool) -> None:
    """Loana's words: typed out when they are new, plain once they have been read."""
    if fresh:
        st.write_stream(_typing(markdown_safe(text)))
    else:
        st.markdown(markdown_safe(text))


def _briefing(officer_name: str, brief: dict | None) -> None:
    """Loana's greeting, in a single row."""
    with st.container(key=BRIEFING_KEY):
        who, words = st.columns([1.4, 5.8], vertical_alignment="center")
        with who:
            loana.header("Triage assistant")
        with words:
            if brief is None:
                said = "I can't reach the worklist right now."
            else:
                said = _opening(brief)
            _say(
                f"{_greeting(officer_name)} {said}",
                fresh=brief is not None and not st.session_state.get(BRIEFED_KEY),
            )
        if brief is not None:
            st.session_state[BRIEFED_KEY] = True


def _opening(brief: dict) -> str:
    """Points at the groups, never at one customer."""
    if any(cohort["total"] for cohort in brief["cohorts"]):
        return "Pick a group below, or tell me which customers you're looking for."
    return "Nothing is flagged for review. Ask me for a different group below."
