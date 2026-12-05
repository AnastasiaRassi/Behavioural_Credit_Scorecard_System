"""ML engineer view: the live model's status line, then one tab per monitoring panel."""
from collections.abc import Callable

import streamlit as st

import api
from tabs import (
    drift,
    explain,
    fairness,
    performance,
    registry,
    segmentation,
    threshold,
)
from theme import stylesheet
from ui.components import guard

TABS = (
    ("Performance", performance.render),
    ("Fairness", fairness.render),
    ("Explainability", explain.render),
    ("Threshold", threshold.render),
    ("Segments", segmentation.render),
    ("Registry", registry.render),
    ("Monitoring", drift.render),
)


def screen(session: dict, header: Callable[[], None]) -> None:
    stylesheet("workspace.css")
    header()
    try:
        settings = api.config()
        colour, label, reason = api.health()
    except api.ServiceUnavailable as exception:
        guard(exception)
        return

    left, right = st.columns([3, 1])
    left.markdown(
        f"**{settings['model_version']}** &nbsp;·&nbsp; "
        f"trained {settings['trained']} &nbsp;·&nbsp; "
        f"{colour} **{label}**"
    )
    right.caption(reason)

    st.caption(
        f"{settings['training_rows']:,} training rows &nbsp;·&nbsp; "
        f"{settings['n_features']} features &nbsp;·&nbsp; "
        f"seeds {'/'.join(str(seed) for seed in settings['seeds'])} &nbsp;·&nbsp; "
        f"evaluated on {settings['test_rows']:,} held-out customers"
    )
    st.divider()

    for tab, (_, render) in zip(st.tabs([name for name, _ in TABS]), TABS):
        with tab:
            render()
