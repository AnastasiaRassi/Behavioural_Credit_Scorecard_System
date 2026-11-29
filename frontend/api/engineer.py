"""What the ML engineer screens read: the model report, fairness, registry, monitoring."""
import streamlit as st

from .client import get, post

# How far production AUC may fall from the evaluated test AUC before the light goes
# amber. A policy choice, not a measurement, so it is the one number kept here.
AUC_TOLERANCE = 0.02


@st.cache_data(ttl=60, show_spinner=False)
def config() -> dict:
    """The model report, keyed as the engineer tabs already expect."""
    report = dict(get("/report"))
    # /report publishes the operating point as `threshold`; the tabs grew up on
    # the artifact's name for it.
    report["threshold_f1_optimal"] = report["threshold"]
    return report


@st.cache_data(ttl=60, show_spinner=False)
def sweep() -> list[dict]:
    return get("/report/threshold-sweep")


@st.cache_data(ttl=60, show_spinner=False)
def cost_curves() -> dict:
    return get("/report/cost-curve")


@st.cache_data(ttl=60, show_spinner=False)
def importance() -> list[dict]:
    return get("/report/feature-importance")


@st.cache_data(ttl=60, show_spinner=False)
def segments() -> dict:
    return get("/segments")


@st.cache_data(ttl=60, show_spinner=False)
def fairness() -> dict:
    """Just the per-attribute detail, which is what the fairness tab renders."""
    return get("/fairness")["detail"]


@st.cache_data(ttl=60, show_spinner=False)
def fairness_verdict() -> dict:
    return get("/fairness")


def four_fifths() -> float:
    """The disparate-impact threshold the audit was judged against."""
    return fairness_verdict()["four_fifths_rule"]


@st.cache_data(ttl=60, show_spinner=False)
def registry() -> list[dict]:
    """Registered versions, flattened into the row shape the registry tab draws."""
    rows = []
    for version in get("/model-versions"):
        metrics = version.get("metrics") or {}
        rows.append(
            {
                "version": version["version"],
                "trained": version["trained_on"][:10],
                "roc_auc": metrics.get("roc_auc"),
                "f1": metrics.get("f1"),
                "fairness_passed": metrics.get("fairness_passed"),
                "fairness_total": metrics.get("fairness_total"),
                "status": "live" if version["is_live"] else "candidate",
            }
        )
    return rows


@st.cache_data(ttl=30, show_spinner=False)
def drift() -> dict:
    return get("/monitoring/drift")


@st.cache_data(ttl=30, show_spinner=False)
def performance() -> dict:
    return get("/monitoring/performance")


def explain(customer: dict) -> dict:
    """Score a hypothetical customer without recording it. Never cached."""
    return post("/explain", customer)


def health() -> tuple[str, str, str]:
    """Status light: (colour, label, reason)."""
    verdict = fairness_verdict()
    if not verdict["passes"]:
        return (
            "🔴", "FAIRNESS BREACH",
            f"{', '.join(verdict['breaches'])} below the four-fifths rule",
        )

    # The baseline is the AUC the artifact was evaluated at; drift is production
    # moving away from it, which only means something once enough outcomes are known.
    baseline = config()["test_metrics"]["roc_auc"]
    live = performance()
    if live["sufficient"] and abs(live["roc_auc"] - baseline) > AUC_TOLERANCE:
        return (
            "🟠", "DRIFT WARNING",
            f"production AUC {live['roc_auc']:.3f} against test {baseline:.3f}",
        )

    return "🟢", "HEALTHY", "all fairness checks pass, AUC within tolerance"


def nearest_sweep_row(threshold: float) -> dict:
    """Closest swept row to a threshold, since the slider moves continuously."""
    return min(sweep(), key=lambda row: abs(row["threshold"] - threshold))
