"""Pure logic behind the officer's review screen: no Streamlit, so it is unit-tested.

A review request is a customer asking a person to look again at the model's rating.
The shapes here are the ones `api.review_requests()` returns.
"""
from datetime import datetime

from ui.formatting import parse_time

OPEN_STATUSES = ("pending", "in_review")
ACTIONS = {
    "no_action": "No action",
    "monitor": "Monitor",
    "contact_customer": "Contact customer",
    "reduce_limit": "Reduce limit",
}
DEFAULT_ACTION = "no_action"
STATUS_LABELS = {
    "pending": "Pending", "in_review": "In review", "resolved": "Resolved", "rejected": "Declined",
}
RISK_BANDS = ("Low", "Medium", "High")

# The case as the cardholder sees it. Stage is 1-based into CASE_STEPS.
CASE_STEPS = ("Submitted", "Under review", "Decision issued")
REQUEST_TAGS = {
    "pending": "Submitted", "in_review": "Under review",
    "resolved": "Reviewed", "rejected": "Declined",
}

NOTE_PREVIEW_CHARS = 140

# Features a cardholder can act on this month; the officer screen checks reasons
# against it. A reason they cannot change is not advice, it is an accusation.
ACTIONABLE = {
    "PAY_1": "Bring the account up to date before the next statement.",
    "PAY_2": "Clearing the older arrears first stops them compounding.",
    "pay_max": "Catching up the worst month has the largest effect.",
    "pay_mean": "Steadily catching up across the months helps most.",
    "pay_months_late": "Each month brought up to date lowers the risk.",
    "months_zero_payment": "Making any payment is much better than none.",
    "PAY_AMT1": "Paying more than the minimum this month helps most.",
    "remaining_credit": "Keeping some credit free gives you room to absorb a bill.",
    "util_1": "Bringing the balance below about 70% of the limit helps.",
    "util_mean": "Lowering the balance over a few months helps steadily.",
    "util_max": "Try not to run the card close to its limit.",
    "repay_ratio_1": "Paying a larger share of the statement each month helps.",
    "repay_ratio_min": "Avoid months where only a small part of the bill is paid.",
    "pay_to_bill_gap": "Closing the gap between what you spend and what you repay helps.",
    # Concept reasons. Account size, recent direction and the limit are not on the list.
    "repayment_status": "Bring the account up to date before the next statement.",
    "share_paid": "Paying a larger share of each bill helps most.",
    "carrying_balance": "Clearing the bill in full, rather than carrying part over, helps.",
    "credit_in_use": "Keeping the balance well below the limit gives you room to absorb a bill.",
}


def waiting_text(requested_at: str, now: datetime) -> str:
    """How long a request has waited, in the largest whole unit."""
    seconds = max((now - parse_time(requested_at)).total_seconds(), 0)
    minutes = int(seconds // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return _plural(minutes, "minute")
    if minutes < 24 * 60:
        return _plural(minutes // 60, "hour")
    return _plural(minutes // (24 * 60), "day")


def _plural(count: int, unit: str) -> str:
    return f"{count} {unit}{'' if count == 1 else 's'}"


def truncate(text: str, limit: int = NOTE_PREVIEW_CHARS) -> str:
    """The text cut at a word boundary, with an ellipsis when something was left out."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


def current_band(detail: dict) -> str:
    """The level an account stands at: the officer's if one was set, else the model's."""
    decided = detail.get("officer_decision")
    if decided:
        return decided["risk_band"]
    latest = detail.get("latest_prediction")
    return latest["risk_band"] if latest else detail["risk_band"]


def is_closed(entries: list[dict]) -> bool:
    """Nothing is left to do: the newest entry is a decision or a declined request."""
    return case_stage(entries) == 3


def open_requests(requests: list[dict]) -> list[dict]:
    """Requests still needing a person, oldest first."""
    waiting = [item for item in requests if item["status"] in OPEN_STATUSES]
    return sorted(waiting, key=lambda item: parse_time(item["requested_at"]))


def pending_count(requests: list[dict]) -> int:
    return sum(item["status"] == "pending" for item in requests)


def conversations(requests: list[dict]) -> list[dict]:
    """Open messages grouped per customer, longest-waiting first.

    Each is the customer's oldest open message (what `card_data` reads) with
    `unread` (how many are open) and `latest` (their newest words).
    """
    grouped: dict[str, list[dict]] = {}
    for item in open_requests(requests):
        grouped.setdefault(item["customer_id"], []).append(item)
    return [
        {**messages[0], "unread": len(messages), "latest": messages[-1]["reason"]}
        for messages in grouped.values()
    ]


def case_stage(entries: list[dict]) -> int | None:
    """Where the newest request stands, or None before any.

    A decision ends the case; a request written after it starts a new one.
    """
    if not entries:
        return None
    newest = entries[-1]
    if newest["kind"] == "decision" or newest["status"] == "rejected":
        return 3
    in_review = any(
        item["kind"] == "message" and item["status"] == "in_review" for item in entries
    )
    return 2 if in_review else 1


def capped(count: int, cap: int) -> str:
    """A count for a badge: "99+" rather than a number that breaks the layout."""
    return f"{cap}+" if count > cap else str(count)


def unread_by_customer(requests: list[dict]) -> dict[str, int]:
    return {item["customer_id"]: item["unread"] for item in conversations(requests)}


def card_data(request: dict, band: str | None, now: datetime) -> dict:
    """Everything one request card draws, with the wording settled."""
    note = request["reason"].strip()
    preview = truncate(note)
    return {
        "name": request.get("full_name") or f"Customer {request['account_number']}",
        "account": request["account_number"],
        "waiting": waiting_text(request["requested_at"], now),
        "note": preview,
        "full_note": note,
        "is_truncated": preview != " ".join(note.split()),
        "status": STATUS_LABELS.get(request["status"], request["status"]),
        "band": band,
    }


def unchangeable_reason(reasons: list[dict], actionable: set[str]) -> str | None:
    """The top reason raising the risk, if the customer cannot act on it."""
    for reason in reasons:
        if reason.get("effect", 0) > 0:
            return None if reason["feature"] in actionable else reason["description"]
    return None
