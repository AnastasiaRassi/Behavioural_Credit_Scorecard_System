"""Reading the officer worklist, and deciding what each role is shown.

The queue itself is precomputed by `train.py`. This module filters it, selects
cohorts from it, summarises it, builds the per-customer detail, and reduces a row
to what a cardholder may see.

That reduction happens here rather than in the frontend on purpose. If the API
returned a cardholder their probability and log-odds effects and the screen
merely declined to draw them, the numbers would still be in the response, one
devtools panel away. What a role cannot see, it is not sent.
"""
from functools import lru_cache

from app.ai.coaching import coach
from app.core.money import money
from app.ml import artifacts, consistency_guard
from app.ml.exceptions import ArtifactsMissing
from app.ml.explainability import describe

BANDS = ("Low", "Medium", "High")


def _last_payment(row) -> float | None:
    """The latest payment actually made in the observed months, not necessarily last month's.

    A zero is a month with no payment, so it is skipped; None if none was made at all.
    """
    for entry in row.get("history") or []:
        if entry["amount_paid"] > 0:
            return entry["amount_paid"]
    return None


# train.py labels queue rows `C-<row position>`, because the frame it builds them
# from is positionally indexed: feature_engineering drops the dataset's own ID
# column. The database records that published id as `customer.account_number`, so
# the artifact's label is translated here, at the one point it enters the system.
#
# Rows are keyed by account number and carry no `customer_id`: the UUID belongs
# to the database, and the API adds it to a row once it has looked the customer
# up (api/dependencies.queued_account).
#
# Source ids are 1-based and positions are 0-based, hence the offset. All of this
# goes away if the queue is ever served from the database instead of a file.
QUEUE_ID_PREFIX = "C-"
QUEUE_ID_OFFSET = 1

CARDHOLDER_MONTH_FIELDS = (
    "month", "label", "payment_status", "payment_status_reading", "bill_amount", "amount_paid",
    "previous_bill",
)

# A page of the worklist. The full queue is thousands of rows, which no officer
# scrolls and no response should carry.
DEFAULT_PAGE = 50
MAX_PAGE = 500


def account_number_for(queue_id: str) -> str:
    """The account number for a label in the queue artifact."""
    if not str(queue_id).startswith(QUEUE_ID_PREFIX):
        # Already an account number. Translating again would silently name a
        # different customer, so leave it alone.
        return str(queue_id)
    position = str(queue_id).removeprefix(QUEUE_ID_PREFIX)
    if not position.isdigit():
        return str(queue_id)
    return str(int(position) + QUEUE_ID_OFFSET)


def all_rows() -> list[dict]:
    """Every queued customer, riskiest first, keyed by their account number."""
    rows = []
    for row in artifacts.officer_queue():
        rows.append(
            consistency_guard.apply_to_row(
                {
                    **{key: value for key, value in row.items() if key != "customer_id"},
                    "account_number": account_number_for(row["customer_id"]),
                }
            )
        )
    return sorted(rows, key=lambda row: row["probability"], reverse=True)


def summarise(rows: list[dict]) -> dict:
    """Counts an officer needs before touching a filter."""
    bands = {band: 0 for band in BANDS}
    for row in rows:
        if row["risk_band"] in bands:
            bands[row["risk_band"]] += 1

    flagged = sum(1 for row in rows if row["flagged"])
    return {
        "in_queue": len(rows),
        "flagged": flagged,
        "not_flagged": len(rows) - flagged,
        "bands": bands,
    }


def filter_rows(
    rows: list[dict],
    *,
    band: str | None = None,
    flagged: bool | None = None,
    search: str | None = None,
    minimum_months_in_arrears: int | None = None,
) -> list[dict]:
    """Narrow the worklist. Unset filters do nothing."""
    selected = rows

    if band:
        selected = [row for row in selected if row["risk_band"] == band]
    if flagged is not None:
        selected = [row for row in selected if row["flagged"] is flagged]
    if minimum_months_in_arrears is not None:
        selected = [
            row for row in selected
            if row["months_in_arrears"] >= minimum_months_in_arrears
        ]
    if search:
        needle = search.strip().lower()
        selected = [
            row for row in selected if needle in row["account_number"].lower()
        ]

    return selected


# A cohort is something an officer reads and ticks through, not a table to scroll.
COHORT_MAX = 25

COHORT_SORTS = {
    "months_in_arrears": "most months in arrears",
    "utilisation_now": "highest utilisation",
    "current_balance": "largest balance",
    "months_with_no_payment": "most months without a payment",
}


def cohort_row(row: dict) -> dict:
    """A worklist row as the triage view shows it: account facts, no score.

    The queue's precomputed probability, band and reasons are dropped here. In the
    triage view a band only ever comes from a prediction an officer ran.
    """
    derived = highlights(row)
    return {
        "account_number": row["account_number"],
        "credit_limit": row["credit_limit"],
        "current_balance": row["current_balance"],
        "last_payment": _last_payment(row),
        "months_in_arrears": row["months_in_arrears"],
        "utilisation_now": derived["utilisation_now"],
        "trajectory": derived["trajectory"],
        "months_with_no_payment": derived["months_with_no_payment"],
    }


def select_cohort(
    rows: list[dict], criteria: dict, scored: set[str], bands: dict[str, str] | None = None
) -> list[dict]:
    """Cohort rows matching `criteria` (a TriageFilter dump), sorted, uncapped.

    `scored` is the account numbers someone has already run a prediction on, used
    by `not_scored`; `bands` maps those accounts to their latest band, used by
    `scored_band`. The database knows both, this module does not.
    """
    selected = [cohort_row(row) for row in rows]

    def at_least(field: str, minimum) -> None:
        nonlocal selected
        if minimum is not None:
            selected = [r for r in selected if (r[field] or 0) >= minimum]

    at_least("months_in_arrears", criteria.get("min_months_in_arrears"))
    at_least("utilisation_now", criteria.get("min_utilisation"))
    at_least("months_with_no_payment", criteria.get("min_months_with_no_payment"))
    at_least("credit_limit", criteria.get("min_credit_limit"))

    if criteria.get("max_credit_limit") is not None:
        selected = [r for r in selected if r["credit_limit"] <= criteria["max_credit_limit"]]
    if criteria.get("trajectory"):
        selected = [r for r in selected if r["trajectory"] == criteria["trajectory"]]
    if criteria.get("not_scored"):
        selected = [r for r in selected if r["account_number"] not in scored]
    if criteria.get("scored_band"):
        bands = bands or {}
        selected = [
            r for r in selected if bands.get(r["account_number"]) == criteria["scored_band"]
        ]

    sort_by = criteria.get("sort_by") or "months_in_arrears"
    # Account number breaks ties, so the same question always lists the same people.
    selected.sort(key=lambda r: (-(r[sort_by] or 0), int(r["account_number"])))
    return selected


def describe_cohort(criteria: dict) -> str:
    """The filter in plain words. Built from the validated filter, never from LLM text."""
    parts = []
    if criteria.get("min_months_in_arrears"):
        parts.append(f"{criteria['min_months_in_arrears']}+ months in arrears")
    if criteria.get("trajectory"):
        parts.append(f"arrears {criteria['trajectory']}")
    if criteria.get("min_utilisation") is not None:
        parts.append(f"utilisation at least {criteria['min_utilisation']:.0%}")
    if criteria.get("min_months_with_no_payment"):
        parts.append(f"no payment in {criteria['min_months_with_no_payment']}+ months")
    if criteria.get("min_credit_limit") is not None:
        parts.append(f"limit at least {money(criteria['min_credit_limit'])}")
    if criteria.get("max_credit_limit") is not None:
        parts.append(f"limit at most {money(criteria['max_credit_limit'])}")
    if criteria.get("not_scored"):
        parts.append("not scored yet")
    if criteria.get("scored_band"):
        parts.append(f"a {criteria['scored_band']} risk score from an officer")

    who = "Customers with " + ", ".join(parts) if parts else "All customers"
    order = COHORT_SORTS[criteria.get("sort_by") or "months_in_arrears"]
    return f"{who}, {order} first."


# The officer's one-click cohorts, in the shape Loana fills. Unscored only, so
# working through one empties it. The briefing counts each of them.
QUICK_COHORTS = (
    ("Getting worse, 2+ months behind", {
        "min_months_in_arrears": 2, "trajectory": "deteriorating", "not_scored": True,
    }),
    ("No payment in 3+ months", {
        "min_months_with_no_payment": 3, "sort_by": "months_with_no_payment",
        "not_scored": True,
    }),
    ("Using 90%+ of their limit", {
        "min_utilisation": 0.9, "sort_by": "utilisation_now", "not_scored": True,
    }),
)

# How each quick cohort reads inside the briefing sentence.
BRIEFING_PHRASES = (
    "getting worse and 2+ months behind",
    "with no payment in 3+ months",
    "using 90%+ of their limit",
)


def briefing(rows: list[dict], scored: set[str]) -> tuple[list[dict], dict | None]:
    """Each quick cohort's size, and the customer to start with.

    The lead is the largest balance among those getting worse: the biggest
    exposure in the group most likely to need a call. None when that group is empty.
    """
    cohorts = []
    lead = None
    for number, (label, criteria) in enumerate(QUICK_COHORTS):
        matching = select_cohort(rows, criteria, scored)
        cohorts.append({"label": label, "filter": criteria, "total": len(matching)})
        if number == 0 and matching:
            lead = max(matching, key=lambda row: row["current_balance"])
    return cohorts, lead


def describe_briefing(cohorts: list[dict], lead: dict | None) -> str:
    """Loana's opening line, written from the counts, never by the LLM."""
    parts = [
        f"**{cohort['total']:,}** {phrase}"
        for cohort, phrase in zip(cohorts, BRIEFING_PHRASES)
        if cohort["total"]
    ]
    if not parts:
        return (
            "Nothing is flagged for review: an officer has already scored everyone in "
            "the quick cohorts. Ask me for a different group below."
        )

    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    # These are ranked by the overnight model; "scored" means an officer ran one.
    text = f"Flagged for review, no officer score yet: {listed}."
    if lead:
        who = lead.get("full_name") or f"account {lead['account_number']}"
        text += (
            f" I'd start with **{who}** (account {lead['account_number']}): "
            f"{lead['months_in_arrears']} of 6 months behind and getting worse, with "
            f"the largest balance in that group at {money(lead['current_balance'])}."
        )
    return text


def find(account_number: str) -> dict | None:
    return next(
        (row for row in all_rows() if row["account_number"] == account_number), None
    )


def live_row(account_number: str, record: dict) -> dict:
    """A queue-shaped row for a customer outside the precomputed queue, scored now.

    The queue holds only the held-out test customers, but every cardholder is owed
    a dashboard. Built by train.officer_queue itself, so a live row cannot drift
    from a precomputed one in shape or in maths.
    """
    return dict(_live_row(account_number, tuple(sorted(record.items()))))


# Stored history does not change between requests, so a score is reused.
@lru_cache(maxsize=2048)
def _live_row(account_number: str, record: tuple) -> dict:
    import pandas as pd

    from app.ml.scorer import CreditScorer
    from app.ml.segmentation import Segmenter
    from app.ml.train import officer_queue

    scorer = CreditScorer()
    frame = pd.DataFrame([dict(record)])
    features = scorer.prepare(frame)
    try:
        segments = Segmenter().assign(features)
    except ArtifactsMissing:
        segments = None
    row = officer_queue(
        scorer.models, features, scorer.probabilities(frame), scorer.threshold,
        scorer.band, segments=segments,
    )[0]
    row.pop("customer_id")
    return consistency_guard.apply_to_row({**row, "account_number": account_number})


def highlights(row: dict) -> dict:
    """Facts an officer would otherwise work out by eye from the history.

    Derived here rather than in the UI (§1) and rather than stored, because every
    one of these follows from the six months the queue already carries; storing
    them would be a second copy able to disagree.
    """
    history = row.get("history") or []
    utilisations = [
        entry["utilisation"] for entry in history if entry["utilisation"] is not None
    ]
    statuses = [entry["payment_status"] for entry in history]

    return {
        "utilisation_now": utilisations[0] if utilisations else None,
        "utilisation_mean": (
            round(sum(utilisations) / len(utilisations), 4) if utilisations else None
        ),
        "trajectory": _trajectory(statuses),
        "months_since_full_payment": _months_since_full_payment(history),
        # Only months with money owed on the bill being paid (the month before's):
        # a zero or credit balance, or a status of settled (-2, -1), is not a miss.
        "months_with_no_payment": sum(
            1 for entry in history
            if entry["amount_paid"] <= 0
            and (entry.get("previous_bill") or 0) > 0
            and entry["payment_status"] >= 0
        ),
        "worst_payment_status": max(statuses) if statuses else None,
    }


def _trajectory(statuses: list[int]) -> str | None:
    """Whether arrears are deepening or easing across the six months.

    `statuses` is most-recent-first, so a lower first value than last means the
    account has improved. Ties are "steady" rather than forced either way.
    """
    if len(statuses) < 2:
        return None

    recent, oldest = statuses[0], statuses[-1]
    if recent > oldest:
        return "deteriorating"
    if recent < oldest:
        return "improving"
    return "steady"


def _months_since_full_payment(history: list[dict]) -> int | None:
    """Months back to the last time the bill was cleared.

    0 means the most recent month was paid in full. None means not in the six
    observed months, which is different from "a long time ago" and is left for
    the caller to word.
    """
    for entry in history:
        # A payment settles the month before's bill; the oldest month's is unknown.
        bill = entry.get("previous_bill")
        if bill is None:
            continue
        if bill > 0 and entry["amount_paid"] >= bill:
            return entry["month"] - 1
        # A zero bill with nothing owed counts as settled.
        if bill <= 0:
            return entry["month"] - 1
    return None


def customer_detail(row: dict) -> dict:
    """Everything a dedicated customer page shows, for one queued customer.

    `row` is a queue row the API has given its `customer_id`.
    """
    return {
        "customer_id": row["customer_id"],
        "account_number": row["account_number"],
        "probability": row["probability"],
        "risk_band": row["risk_band"],
        "flagged": row["flagged"],
        "credit_limit": row["credit_limit"],
        "current_balance": row["current_balance"],
        "last_payment": _last_payment(row),
        "months_in_arrears": row["months_in_arrears"],
        "segment": row.get("segment"),
        "history": row.get("history") or [],
        "highlights": highlights(row),
        "reasons": row["reasons"],
        "model_band": row.get("model_band"),
        "guard_flags": row.get("guard_flags", []),
        "needs_review": row.get("needs_review", False),
    }


def unpredicted_view(row: dict) -> dict:
    """The account before anyone has asked for a prediction: figures and history only.

    No band, reasons or coaching. The queue row holds a precomputed score, but the
    cardholder sees model output only once a prediction has been run and stored.
    """
    return {
        "customer_id": row["customer_id"],
        "account_number": row["account_number"],
        "predicted": False,
        "risk_band": None,
        "needs_attention": False,
        "credit_limit": row["credit_limit"],
        "current_balance": row["current_balance"],
        "last_payment": _last_payment(row),
        "months_in_arrears": row["months_in_arrears"],
        "reasons": [],
        "coaching": None,
        "history": [
            {key: entry.get(key) for key in CARDHOLDER_MONTH_FIELDS}
            for entry in row.get("history") or []
        ],
    }


def cardholder_view(row: dict, stored_prediction=None, record=None) -> dict:
    """What a cardholder is told about their own account.

    Carries the band, whether the account needs attention, and the reasons in
    plain language. Deliberately omits the probability, the threshold and the
    log-odds effects: a cardholder is owed an explanation they can act on, not a
    number they cannot calibrate and would reasonably misread as a verdict.

    Reasons keep their direction, so the screen can separate what is driving the
    risk from what is working in the customer's favour.

    `stored_prediction`, when given, is a score an officer ran on this customer.
    Its band and reasons replace the queue's, so both sides of a conversation are
    looking at the same prediction. The reduction still applies: a fresher score
    does not mean a cardholder is sent the number.

    `record` is the raw account input, used only for the one-month search behind
    the coaching text. Without it the text says the search could not run.
    """
    band = row["risk_band"]
    needs_attention = row["flagged"]
    reasons = row["reasons"]

    if stored_prediction is not None:
        band = stored_prediction.risk_band
        needs_attention = stored_prediction.flagged
        stored_reasons = (stored_prediction.explanation or {}).get("reasons")
        if stored_reasons:
            reasons = stored_reasons

    coaching = coach(row["account_number"], band, reasons, record)

    return {
        "customer_id": row["customer_id"],
        "account_number": row["account_number"],
        "predicted": True,
        "risk_band": band,
        "needs_attention": needs_attention,
        "credit_limit": row["credit_limit"],
        "current_balance": row["current_balance"],
        "last_payment": _last_payment(row),
        "months_in_arrears": row["months_in_arrears"],
        "reasons": [
            {
                "feature": reason["feature"],
                # Re-worded from the raw value: stored text can predate the current wording.
                "description": (
                    describe(reason["feature"], reason["value"])
                    if reason.get("value") is not None
                    else reason["description"]
                ),
                # Stored reasons already carry the direction; queue rows carry
                # the effect it was derived from.
                "raises_risk": reason.get("raises_risk", reason.get("effect", 0) > 0),
            }
            for reason in reasons
        ],
        "coaching": coaching.to_dict(),
        # The same months the officer sees, without utilisation: the chart needs
        # bills, payments and status, and none of it is the score.
        "history": [
            {key: entry.get(key) for key in CARDHOLDER_MONTH_FIELDS}
            for entry in row.get("history") or []
        ],
    }
