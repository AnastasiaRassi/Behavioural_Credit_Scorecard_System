"""Officer reviews: the cards for customers asking for a human review."""
from datetime import datetime, timezone
from html import escape

import streamlit as st

import api
from components import BAND_ICONS
from ui import review
from ui.components import flatten, show
from views.officer import state
from views.officer.state import NOTICE_KEY

# Request cards drawn on the landing, longest waiting first; each one costs a lookup.
REQUEST_CARDS = 10


def render(requests: list[dict], officer_email: str) -> None:
    waiting = review.conversations(requests)
    st.subheader("Customers asking for a human review")
    st.caption(
        f"{len(waiting)} waiting · {review.pending_count(requests)} unread requests. "
        "A review is when a person decides whether the model's rating should stand."
    )
    if not waiting:
        st.info("No customers are waiting for a review.")
        return

    now = datetime.now(timezone.utc)
    for item in waiting[:REQUEST_CARDS]:
        _request_card(item, _band(item["customer_id"]), now, officer_email)
    hidden = len(waiting) - REQUEST_CARDS
    if hidden > 0:
        st.caption(
            f"Showing the {REQUEST_CARDS} longest waiting. {hidden:,} more are waiting; "
            "each one is flagged 🔔 in the worklist and opens from search."
        )


def _band(customer_id: str) -> str | None:
    """The band from the latest prediction an officer ran, or None if nobody has."""
    try:
        latest = api.customer_detail(customer_id)["latest_prediction"]
    except api.ServiceUnavailable:
        return None
    return latest["risk_band"] if latest else None


def _approve(customer_id: str, officer_email: str) -> None:
    """Accept the request and open the conversation."""
    try:
        api.approve_review(customer_id, officer_email)
    except api.ServiceUnavailable as exception:
        st.session_state[NOTICE_KEY] = {"customer_id": customer_id, "ok": False, "text": str(exception)}
        return
    state.open_conversation(customer_id)


def _reject(customer_id: str, officer_email: str) -> None:
    """Decline the request; the card leaves the list."""
    try:
        api.reject_review(customer_id, officer_email)
    except api.ServiceUnavailable as exception:
        st.session_state[NOTICE_KEY] = {"customer_id": customer_id, "ok": False, "text": str(exception)}


def _request_card(item: dict, band: str | None, now: datetime, officer_email: str) -> None:
    card = review.card_data({**item, "reason": item["latest"]}, band, now)
    unread = item["unread"]
    with st.container(border=True, key=f"request_card_{item['request_id']}"):
        show(_card_head(
            card["name"],
            f"Account {card['account']} · waiting {card['waiting']} · "
            f"{unread} unread request{'' if unread == 1 else 's'}",
            card["band"],
        ))
        show(_quote(card["note"]))
        if card["is_truncated"]:
            with st.expander("Read the full note"):
                show(_quote(card["full_note"]))
        # Pending opens by accepting; in review is already accepted, so it just opens.
        pending = item["status"] == "pending"
        open_column, reject_column, _ = st.columns([1.6, 1.6, 4])
        open_column.button(
            "Open review",
            key=f"{'approve' if pending else 'review'}_{item['request_id']}",
            on_click=_approve if pending else state.open_conversation,
            args=(item["customer_id"], officer_email) if pending else (item["customer_id"],),
        )
        reject_column.button(
            "Reject request", key=f"reject_{item['request_id']}",
            on_click=_reject, args=(item["customer_id"], officer_email),
        )


def _card_head(title: str, meta: str, band: str | None) -> str:
    """Who the request is from, a line of detail, and the model's band. Hover-raises (styles/global/officer.css)."""
    return flatten(f"""
<div class="officer-card-head officer-card-head--lift">
<div>
<div class="officer-card-title">{escape(title)}</div>
<div class="officer-card-meta">{escape(meta)}</div>
</div>
{_band_badge(band)}
</div>
""")


def _band_badge(band: str | None) -> str:
    if band not in BAND_ICONS:
        return ""
    return (
        f'<span class="officer-badge officer-badge--{band}">'
        f"{BAND_ICONS[band]} {escape(band)} risk</span>"
    )


def _quote(text: str) -> str:
    """The customer's own words, set apart from the model's."""
    return f'<blockquote class="officer-quote">{escape(text)}</blockquote>'
