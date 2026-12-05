"""The one stylesheet loader: every rule lives in frontend/styles/, none in Python.

`apply()` injects styles/global/ once per run; `stylesheet(name)` injects one
screen's sheet after it, so the screen's rules win ties. Images are inlined from
assets/ wherever a sheet writes one of the `IMAGES` placeholders. Sheets are
re-read every run so CSS edits show on the next rerun.
"""
import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st

from theme.palette import css_variables

FRONTEND = Path(__file__).resolve().parent.parent
STYLES = FRONTEND / "styles"
ASSETS = FRONTEND / "assets"

# Cascade order. base.css stays first (it holds the font @import), and widgets.css
# follows the feature sheets so its rules win equal-specificity ties.
GLOBAL = ("base", "loana", "cardholder", "review", "widgets", "officer")

IMAGES = {
    "__BACKDROP__": "gradient-bg.jpg",
    "__LOGO__": "creditrait-logo.png",
    "__PHOTO__": "login-bg.jpg",
    "__AVATAR__": "loana.png",
}


@lru_cache(maxsize=None)
def image_uri(filename: str) -> str:
    path = ASSETS / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. It ships with the app; restore it from version control.")
    kind = "png" if path.suffix == ".png" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _read(relative: str) -> str:
    css = (STYLES / relative).read_text(encoding="utf-8")
    for placeholder, filename in IMAGES.items():
        if placeholder in css:
            css = css.replace(placeholder, image_uri(filename))
    return css


def _global() -> str:
    css = "\n".join(_read(f"global/{name}.css") for name in GLOBAL)
    # The variables go last: an @import is ignored once any rule precedes it.
    return f"<style>\n{css}\n{css_variables()}\n</style>"


def apply() -> None:
    """Inject the global sheets. Call once per run, immediately after set_page_config."""
    st.markdown(_global(), unsafe_allow_html=True)


def stylesheet(name: str) -> None:
    """Inject styles/<name> for the screen being drawn."""
    st.markdown(f"<style>{_read(name)}</style>", unsafe_allow_html=True)


def set_variables(**values: str) -> None:
    """Set CSS custom properties on :root for values only known at run time.

    `set_variables(nav_badge='"3"')` sets `--nav-badge`; the rule using it stays in CSS.
    """
    declarations = " ".join(f"--{name.replace('_', '-')}: {value};" for name, value in values.items())
    st.markdown(f"<style>:root {{ {declarations} }}</style>", unsafe_allow_html=True)
