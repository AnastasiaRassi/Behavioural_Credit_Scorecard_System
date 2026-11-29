"""The one palette, shared by the charts and the stylesheets.

Colour carries meaning on this dashboard. Green, amber and red mean risk band and
audit outcome; blue is the neutral series colour and the interface accent. Keeping
the accent out of the traffic-light range stops a button or an active tab from
reading as a verdict.

Import colours from here rather than repeating literals, so a chart cannot drift
away from the band colour it is meant to match. The stylesheets read the same
values as `var(--ct-<name>)`.
"""

# Risk bands and audit outcomes. The only three colours allowed to mean something.
LOW = "#35B36A"
MEDIUM = "#D97706"
HIGH = "#DC2626"

# Neutral series and interface accent. Mirrors primaryColor in .streamlit/config.toml.
ACCENT = "#4C8DF6"

# Loana AI's card. Not a risk colour: it only ever fills the assistant's column.
LOANA = "#00C588"
LOANA_INK = "#073B2D"

# Cardholder timeline: neon mint for what was paid.
PAID = "#00E699"

BAND_COLOURS = {"Low": LOW, "Medium": MEDIUM, "High": HIGH}
BAND_ICONS = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}

# Chart furniture: espresso text and warm stone on white cards.
TEXT = "#1C1917"
MUTED = "#78716C"
GRID = "#E6E2DE"
SURFACE = "#FFFFFF"
# Captions sit straight on the grey backdrop, where MUTED is too faint to read.
CAPTION = "#0F172A"

FONT = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", "Helvetica Neue", '
    "Arial, sans-serif"
)


def css_variables() -> str:
    """Every hex colour above as a `--ct-*` custom property on :root."""
    declarations = " ".join(
        f"--ct-{name.lower().replace('_', '-')}: {value};"
        for name, value in globals().items()
        if name.isupper() and isinstance(value, str) and value.startswith("#")
    )
    return f":root {{ {declarations} }}"
