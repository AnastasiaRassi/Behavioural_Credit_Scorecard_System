"""How values are written on screen: money and timestamps. No Streamlit."""
from datetime import datetime, timezone

from config import CURRENCY, TWD_PER_USD


def to_usd(value: float) -> float:
    return value / TWD_PER_USD


def money(value: float) -> str:
    """`US$387` from a TWD value, matching the backend's formatting."""
    dollars = to_usd(value)
    sign = "-" if dollars < 0 else ""
    return f"{sign}{CURRENCY}{abs(dollars):,.0f}"


def money_or_none(value: float | None) -> str:
    """A missing amount (no payment made) reads as a word, never US$0."""
    return "None" if value is None else money(value)


def markdown_safe(text: str) -> str:
    """Escape `$` so two amounts on one line are not read as LaTeX by st.markdown."""
    return text.replace("$", r"\$")


def html_safe(text: str) -> str:
    """For already HTML-escaped text: an entity, since a backslash would show inside raw HTML."""
    return text.replace("$", "&#36;")


def parse_time(value: str) -> datetime:
    """An ISO timestamp as an aware UTC datetime; a naive one is taken as UTC."""
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def format_time(value: str) -> str:
    return parse_time(value).strftime("%d %b %Y, %H:%M")
