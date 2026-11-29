"""The dashboard's look, applied once at startup.

palette.py names the colours, charts.py styles Altair, styles.py injects the CSS,
and each area of the screen has its own .css file beside them.
"""
from theme import charts  # noqa: F401  registers the Altair theme
from theme.palette import (
    ACCENT,
    BAND_COLOURS,
    BAND_ICONS,
    CAPTION,
    FONT,
    GRID,
    HIGH,
    LOANA,
    LOANA_INK,
    LOW,
    MEDIUM,
    MUTED,
    PAID,
    SURFACE,
    TEXT,
)
from theme.styles import apply
