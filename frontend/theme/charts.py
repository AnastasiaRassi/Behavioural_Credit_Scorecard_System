"""The shared Altair theme, registered on import."""
import altair as alt

from theme.palette import ACCENT, FONT, GRID, HIGH, LOW, MEDIUM, MUTED, TEXT


@alt.theme.register("credit_risk", enable=True)
def _chart_theme() -> alt.theme.ThemeConfig:
    """Shared chart styling, so no tab has to restate fonts, grid or axis colour."""
    return alt.theme.ThemeConfig(
        {
            "config": {
                "background": "transparent",
                "font": FONT,
                "view": {"stroke": "transparent", "continuousHeight": 300},
                "axis": {
                    "labelColor": MUTED,
                    "titleColor": MUTED,
                    "labelFontSize": 11,
                    "titleFontSize": 11,
                    "titleFontWeight": 600,
                    "titlePadding": 10,
                    "gridColor": GRID,
                    "domainColor": GRID,
                    "tickColor": GRID,
                },
                "legend": {
                    "labelColor": TEXT,
                    "titleColor": MUTED,
                    "labelFontSize": 11,
                    "titleFontSize": 11,
                    "symbolType": "square",
                },
                "title": {"color": TEXT, "fontSize": 14, "fontWeight": 600, "anchor": "start"},
                "range": {"category": [ACCENT, LOW, MEDIUM, HIGH, MUTED]},
                "bar": {"color": ACCENT, "cornerRadiusEnd": 3},
                "line": {"color": ACCENT, "strokeWidth": 2},
                "point": {"color": ACCENT, "filled": True},
                "rule": {"color": MUTED},
            }
        }
    )
