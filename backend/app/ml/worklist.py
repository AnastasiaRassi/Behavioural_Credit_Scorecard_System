"""Reading the officer worklist, and deciding what each role is shown.

The queue itself is precomputed by `train.py`. This module filters it, selects
cohorts from it, summarises it, builds the per-customer detail, and reduces a row
to what a cardholder may see.

That reduction happens here rather than in the frontend on purpose. If the API
returned a cardholder their probability and log-odds effects and the screen
merely declined to draw them, the numbers would still be in the response, one
devtools panel away. What a role cannot see, it is not sent.
"""
import operator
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


# How each column reads in the line above the worklist.
COLUMN_LABELS = {
    "account_number": "account number",
    "full_name": "name",
    "months_in_arrears": "months behind",
    "trajectory": "trend",
    "credit_limit": "credit limit",
    "current_balance": "balance",
    "utilisation_now": "limit used",
    "months_with_no_payment": "months without payment",
    "last_payment": "last payment",
    "risk_band": "officer score",
}
MONEY_COLUMNS = ("credit_limit", "current_balance", "last_payment")
OPERATOR_WORDS = {
    "eq": "is", "ne": "is not", "lt": "under", "le": "at most", "gt": "over",
    "ge": "at least", "contains": "contains", "starts_with": "starts with",
    "ends_with": "ends with",
}
COMPARISONS = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
    "gt": operator.gt, "ge": operator.ge,
    "contains": lambda held, wanted: wanted in held,
    "starts_with": str.startswith, "ends_with": str.endswith,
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


def _comparable(column: str, value):
    if isinstance(value, str):
        return int(value) if column == "account_number" and value.isdigit() else value.casefold()
    return value


def _matches(row: dict, condition: dict) -> bool:
    column, op = condition["column"], condition["op"]
    held = _comparable(column, row.get(column))
    wanted = _comparable(column, condition["value"])
    if held is None or wanted is None:
        # A missing value is only ever equal, or unequal, to "none".
        return (op == "eq" and held == wanted) or (op == "ne" and held != wanted)
    if column in MONEY_COLUMNS and op in ("eq", "ne"):
        # Asked in whole US$, held in TWD: equal means the same figure on screen.
        held, wanted = money(held), money(wanted)
    return COMPARISONS[op](held, wanted)


def select_cohort(
    rows: list[dict], criteria: dict,
    bands: dict[str, str] | None = None, names: dict[str, str] | None = None,
) -> list[dict]:
    """Cohort rows matching `criteria` (a TriageFilter dump), sorted, uncapped.

    `bands` maps scored accounts to their latest officer-run band and `names`
    accounts to names. The database knows both, this module does not.
    """
    bands, names = bands or {}, names or {}
    conditions = criteria.get("conditions") or []
    either = criteria.get("either") or []
    sort_by = criteria.get("sort_by") or "months_in_arrears"
    selected = []
    for queued in rows:
        row = cohort_row(queued)
        account = row["account_number"]
        seen = {**row, "risk_band": bands.get(account), "full_name": names.get(account)}
        if all(_matches(seen, c) for c in conditions) and (
            not either or any(_matches(seen, c) for c in either)
        ):
            selected.append((_comparable(sort_by, seen[sort_by]), row))

    # Account number breaks ties, so the same question always lists the same people.
    selected.sort(key=lambda pair: int(pair[1]["account_number"]))
    present = [pair for pair in selected if pair[0] is not None]
    present.sort(key=lambda pair: pair[0], reverse=criteria.get("descending", True))
    missing = [pair for pair in selected if pair[0] is None]
    return [row for _, row in present + missing]


def _describe_condition(condition: dict) -> str:
    column, op, value = condition["column"], condition["op"], condition["value"]
    if column == "risk_band" and value is None:
        return "not scored yet" if op == "eq" else "scored by an officer"
    if value is None:
        shown = "none"
    elif column in MONEY_COLUMNS:
        shown = money(value)
    elif column == "utilisation_now":
        shown = f"{value:.0%}"
    elif column == "full_name":
        shown = f"“{value}”"
    elif isinstance(value, float):
        shown = f"{value:g}"
    else:
        shown = str(value)
    return f"{COLUMN_LABELS[column]} {OPERATOR_WORDS[op]} {shown}"


def describe_cohort(criteria: dict) -> str:
    """The filter in plain words. Built from the validated filter, never from LLM text."""
    parts = [_describe_condition(c) for c in criteria.get("conditions") or []]
    either = [_describe_condition(c) for c in criteria.get("either") or []]
    if either:
        parts.append(" or ".join(either))

    who = "Customers with " + ", ".join(parts) if parts else "All customers"
    sort_by = criteria.get("sort_by") or "months_in_arrears"
    descending = criteria.get("descending", True)
    if sort_by == "full_name":
        order = "Z to A" if descending else "A to Z"
    else:
        order = "highest first" if descending else "lowest first"
    return f"{who}, sorted by {COLUMN_LABELS[sort_by]}, {order}."


# The officer's one-click cohorts, in the shape Loana fills. Unscored only, so
# working through one empties it. The briefing counts each of them.
_NOT_SCORED = {"column": "risk_band", "op": "eq", "value": None}
QUICK_COHORTS = (
    ("Getting worse, 2+ months behind", {"conditions": [
        {"column": "months_in_arrears", "op": "ge", "value": 2},
        {"column": "trajectory", "op": "eq", "value": "deteriorating"},
        _NOT_SCORED,
    ]}),
    ("No payment in 3+ months", {"conditions": [
        {"column": "months_with_no_payment", "op": "ge", "value": 3}, _NOT_SCORED,
    ], "sort_by": "months_with_no_payment"}),
    ("Using 90%+ of their limit", {"conditions": [
        {"column": "utilisation_now", "op": "ge", "value": 0.9}, _NOT_SCORED,
    ], "sort_by": "utilisation_now"}),
)

# How each quick cohort reads inside the briefing sentence.
BRIEFING_PHRASES = (
    "getting worse and 2+ months behind",
    "with no payment in 3+ months",
    "using 90%+ of their limit",
)


def briefing(rows: list[dict], scored: set[str]) -> list[dict]:
    """Each quick cohort's size."""
    statuses = dict.fromkeys(scored, "scored")
    return [
        {"label": label, "filter": criteria,
         "total": len(select_cohort(rows, criteria, statuses))}
        for label, criteria in QUICK_COHORTS
    ]


def describe_briefing(cohorts: list[dict]) -> str:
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
    return f"Flagged for review, no officer score yet: {listed}."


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
