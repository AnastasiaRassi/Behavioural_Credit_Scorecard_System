"""The worklist: the cohort to tick, page through, predict and open."""

import streamlit as st

import api
from components import BAND_ICONS
from ui import review
from ui.components import guard
from ui.formatting import markdown_safe, money
from views.officer import state
from views.officer.state import (
    COHORT_ERROR_KEY,
    COHORT_FILTER_KEY,
    COHORT_KEY,
    EDITOR_VERSION_KEY,
    JUST_SCORED_KEY,
    OFFSET_KEY,
    TICK_PREFIX,
    UNREAD_CAP,
)

# The backend caps "predict selected" at the same number.
MAX_PREDICT = 10

EMPTY_WORKLIST = (
    "No customers pulled in yet. Choose a group above, or ask for one, such as "
    "*customers three months behind and getting worse*."
)

# TriageFilter's default limit.
PAGE_SIZE = 10

# Relative widths of the worklist's columns: tick, five facts, the dashboard link.
WORKLIST_HEADINGS = (
    "", "Account", "Customer", "In arrears", "Trend", "Used", "No payment", "Balance", "",
)

WORKLIST_WIDTHS = (0.45, 0.9, 2.1, 0.9, 1.1, 0.7, 0.95, 1.0, 2.0)


def show_cohort(page: dict, criteria: dict, offset: int = 0) -> None:
    """Make this cohort the worklist, forgetting the previous one's ticks."""
    st.session_state[COHORT_KEY] = page
    st.session_state[COHORT_FILTER_KEY] = criteria
    st.session_state[OFFSET_KEY] = offset
    st.session_state.pop(JUST_SCORED_KEY, None)
    _clear_ticks()


def _clear_ticks() -> None:
    st.session_state[EDITOR_VERSION_KEY] = st.session_state.get(EDITOR_VERSION_KEY, 0) + 1


def pull_cohort(criteria: dict) -> None:
    """Pull the cohort for a filter without asking Loana."""
    try:
        show_cohort(api.cohort(criteria), criteria)
    except api.ServiceUnavailable as exception:
        st.session_state[COHORT_ERROR_KEY] = str(exception)


def _turn_page(offset: int) -> None:
    criteria = st.session_state[COHORT_FILTER_KEY]
    try:
        show_cohort(api.cohort(criteria, offset), criteria, offset)
    except api.ServiceUnavailable as exception:
        st.session_state[COHORT_ERROR_KEY] = str(exception)


def _pager(total: int) -> None:
    """Previous and Next under the worklist; the filter's limit is the page size."""
    size = (st.session_state.get(COHORT_FILTER_KEY) or {}).get("limit") or PAGE_SIZE
    if total <= size:
        return
    offset = st.session_state.get(OFFSET_KEY, 0)
    previous, where, following = st.columns([1, 3, 1], vertical_alignment="center")
    previous.button(
        "← Previous", key="officer_previous_page", width="stretch", disabled=offset == 0,
        on_click=_turn_page, args=(max(offset - size, 0),),
    )
    where.markdown(
        f'<div class="worklist-page">Page {offset // size + 1:,} of '
        f"{(total + size - 1) // size:,}</div>",
        unsafe_allow_html=True,
    )
    following.button(
        "Next →", key="officer_next_page", width="stretch", disabled=offset + size >= total,
        on_click=_turn_page, args=(offset + size,),
    )


def _tick_key(customer_id: str) -> str:
    return f"{TICK_PREFIX}{st.session_state.get(EDITOR_VERSION_KEY, 0)}_{customer_id}"


def _tick_all(rows: list[dict], key: str) -> None:
    for row in rows:
        st.session_state[_tick_key(row["customer_id"])] = st.session_state[key]


def render(officer_email: str, unread: dict[str, int]) -> None:
    """The filtered cohort, to tick, predict and open."""
    st.subheader("Worklist")
    if st.session_state.pop(COHORT_ERROR_KEY, None):
        st.warning("Could not load that cohort. Is the API running?")

    page = st.session_state.get(COHORT_KEY)
    if not page:
        st.info(EMPTY_WORKLIST)
        return

    _just_scored()
    rows = page["rows"]
    first = st.session_state.get(OFFSET_KEY, 0) + 1
    showing = (
        f" Showing {first:,}–{first + len(rows) - 1:,} of {page['total']:,}." if rows else ""
    )
    st.caption(f"{markdown_safe(page['description'])}{showing}")
    if not rows:
        st.info("Nobody matches. Pick a group above, or ask LOANA for another.")
        return

    with st.container(key="officer_worklist"):
        with st.container(key="worklist_head"):
            _worklist_header(rows)
        for row in rows:
            _worklist_row(row, unread.get(row["customer_id"], 0))
    _pager(page["total"])
    chosen = [row for row in rows if st.session_state.get(_tick_key(row["customer_id"]))]

    too_many = len(chosen) > MAX_PREDICT
    if st.button(
        f"Predict selected ({len(chosen)})", type="primary", width="stretch",
        disabled=not chosen or too_many, key="officer_predict_selected",
    ):
        _predict_selected(chosen, officer_email)
    if too_many:
        st.caption(f"Up to {MAX_PREDICT} at a time.")


def _worklist_header(rows: list[dict]) -> None:
    columns = st.columns(WORKLIST_WIDTHS, vertical_alignment="center")
    key = f"{TICK_PREFIX}all_{st.session_state.get(EDITOR_VERSION_KEY, 0)}"
    columns[0].checkbox(
        "Select all", key=key, label_visibility="collapsed",
        on_change=_tick_all, args=(rows, key),
    )
    for column, heading in zip(columns[1:], WORKLIST_HEADINGS[1:]):
        if heading:
            column.markdown(f'<span class="worklist-heading">{heading}</span>', unsafe_allow_html=True)


def _worklist_row(row: dict, unread: int = 0) -> None:
    customer_id = row["customer_id"]
    band = row["last_risk_band"]
    utilisation = row["utilisation_now"]
    name = row["full_name"] or "-"
    # Customers waiting on a reply stand out in whatever cohort they land in.
    if unread:
        name += f" &nbsp;🔔 {review.capped(unread, UNREAD_CAP)}"
    if band:
        name += f" &nbsp;{BAND_ICONS[band]} {band}"

    with st.container(key=f"worklist_row_{customer_id}"):
        columns = st.columns(WORKLIST_WIDTHS, vertical_alignment="center")
        columns[0].checkbox(
            f"Select {row['account_number']}", key=_tick_key(customer_id),
            label_visibility="collapsed",
        )
        for column, value in zip(columns[1:-1], (
            row["account_number"],
            name,
            f"{row['months_in_arrears']} of 6",
            (row["trajectory"] or "-").capitalize(),
            "-" if utilisation is None else f"{utilisation:.0%}",
            f"{row['months_with_no_payment']} of 5",
            markdown_safe(money(row['current_balance'])),
        )):
            column.markdown(value)
        columns[-1].button(
            "View user dashboard →", key=f"officer_open_{customer_id}", type="tertiary",
            on_click=state.select, args=(customer_id,),
        )


def _just_scored() -> None:
    """The customers the last "predict selected" scored, each one click from its analysis."""
    scored = st.session_state.get(JUST_SCORED_KEY)
    if not scored:
        return
    flagged = sum(1 for item in scored if item["flagged"])
    with st.container(border=True):
        st.markdown(
            f"**Scored {len(scored)}** · {flagged} "
            f"{'needs' if flagged == 1 else 'need'} attention. Open one to see why."
        )
        for item in scored:
            st.button(
                f"{BAND_ICONS[item['risk_band']]} {item['risk_band']} · {item['label']}",
                key=f"officer_scored_{item['customer_id']}", width="stretch",
                on_click=state.select, args=(item["customer_id"],),
            )


def _predict_selected(chosen: list[dict], officer_email: str) -> None:
    """Score the ticked customers and write each band into the worklist."""
    with st.spinner(f"Predicting for {len(chosen)} customers..."):
        try:
            scores = api.predict_selected(
                [row["customer_id"] for row in chosen], scored_by=officer_email
            )
        except api.ServiceUnavailable as exception:
            guard(exception)
            return

    by_id = {row["customer_id"]: score for row, score in zip(chosen, scores)}
    for row in st.session_state[COHORT_KEY]["rows"]:
        if row["customer_id"] in by_id:
            row["last_risk_band"] = by_id[row["customer_id"]]["risk_band"]
    _clear_ticks()
    st.session_state[JUST_SCORED_KEY] = [
        {
            "customer_id": row["customer_id"],
            "label": state.match_label(row),
            "risk_band": score["risk_band"],
            "flagged": score["flagged"],
        }
        for row, score in zip(chosen, scores)
    ]
    st.rerun()
