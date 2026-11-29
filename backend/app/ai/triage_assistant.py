"""Loana AI triage: turns an officer's request into a cohort filter.

The LLM's only job is to fill a `TriageFilter`. Its prose is never shown: the
reply is written from the validated filter (`worklist.describe_cohort`), so it
cannot claim a count, a customer or a risk the data does not back. It never
scores anyone and never sees a probability; it sees no customer data at all.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Mapping, Sequence

from pydantic import ValidationError

from app.ai import llm_client
from app.ai.exceptions import LlmBadResponse, error_for
from app.ai.assistant import MAX_HISTORY
from app.core.money import TWD_PER_USD
from app.ml import worklist
from app.ml.worklist import MONEY_COLUMNS
from app.schemas.worklist import COHORT_MAX, TriageFilter

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v2.0-triage"

SYSTEM_PROMPT = """You are Loana AI in CrediTrait, a credit card prototype. You turn a loan officer's request into a filter over the customer list.
You see no customer, score or risk. You only write the filter.

Columns:
- account_number: number.
- full_name: text. Compare with eq, contains, starts_with or ends_with.
- months_in_arrears: 0-6, months behind out of the last six ("behind", "late", "in arrears").
- trajectory: "improving", "steady" or "deteriorating" ("getting worse").
- credit_limit, current_balance, last_payment: amounts in US$, written as plain numbers. last_payment is null if they never paid.
- utilisation_now: share of the limit used, 0.9 is 90%.
- months_with_no_payment: 0-5, months where money was owed and nothing was paid.
- risk_band: the score an officer ran: "Low", "Medium" or "High"; null means not scored yet. "not scored" is exactly {"column": "risk_band", "op": "eq", "value": null}.

Operators: eq, ne, lt, le, gt, ge, contains, starts_with, ends_with.

Answer with one JSON object and nothing else:
{"filter": {"conditions": [...], "either": [...], "sort_by": column, "descending": true or false, "limit": n}}
- conditions: every one must hold. Each is {"column": ..., "op": ..., "value": ...}. A range is two conditions.
- either: at least one must hold. Use it for "or".
- sort_by, descending: the order. Default months_in_arrears, descending.
- limit: how many to show. Default 10; use the officer's number, at most 500.
Leave out what was not asked for. {"filter": {}} means everyone ("show all", "reset", "clear").
Answer {"filter": null} when the request is not about choosing customers, or when any part of it cannot be expressed with these columns. Never drop or guess a part.

Example: "20 customers behind 2 to 4 months whose name starts with S, smallest balance first"
{"filter": {"conditions": [{"column": "months_in_arrears", "op": "ge", "value": 2}, {"column": "months_in_arrears", "op": "le", "value": 4}, {"column": "full_name", "op": "starts_with", "value": "S"}], "sort_by": "current_balance", "descending": false, "limit": 20}}

Example: "limit under US$2,000 or already scored high, not getting worse"
{"filter": {"conditions": [{"column": "trajectory", "op": "ne", "value": "deteriorating"}], "either": [{"column": "credit_limit", "op": "lt", "value": 2000}, {"column": "risk_band", "op": "eq", "value": "High"}]}}"""

CURRENT_FILTER_PROMPT = """The officer's screen already has this filter:
{current}
Decide which kind of request the latest one is:
- A refinement starts from the list on screen ("only those...", "and...", "also...", "of these...", "sort them..."): return this filter with the change.
- Anything else ("show me...", "customers who...", "now show...") is a new group: return only what the request itself says and drop every condition above.
A number in the request always replaces the one above."""

TEMPLATE_NOTE = "LOANA could not read that request. The worklist is unchanged."
NOT_APPLIED = "LOANA can't filter by that. The worklist is unchanged."

# A payment settles the previous month's bill, which the oldest month lacks.
MAX_UNPAID_MONTHS = 5


@dataclass(frozen=True)
class TriageTurn:
    reply: str
    source: str
    note: str
    filter: TriageFilter | None
    failure: str | None
    # How the turn was made, for the triage log.
    llm_model: str = "none"
    latency_ms: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    rejected_reply: str | None = None


def interpret(
    messages: Sequence[Mapping[str, str]], current: TriageFilter | None = None
) -> TriageTurn:
    """A filter for the officer's latest request. Always returns a turn.

    `messages` is the conversation so far and must end with the officer's request.
    `current` is the filter on screen, which the officer may have set by hand.
    """
    conversation = [{"role": m["role"], "content": m["content"]} for m in messages]
    system = SYSTEM_PROMPT
    shown = current.model_dump(exclude_defaults=True) if current else {}
    _convert(shown, lambda amount: round(amount / TWD_PER_USD))
    if shown:
        system += "\n\n" + CURRENT_FILTER_PROMPT.format(current=json.dumps(shown))
    call = llm_client.chat(
        [{"role": "system", "content": system}] + conversation[-MAX_HISTORY:]
    )

    made = {
        "llm_model": call.model or "none",
        "latency_ms": call.latency_ms,
        "prompt_tokens": call.prompt_tokens,
        "completion_tokens": call.completion_tokens,
    }
    failure = call.failure
    if call.text is not None:
        parsed, failure = parse(call.text)
        if failure is None:
            if parsed is None:
                return TriageTurn(NOT_APPLIED, "model", NOT_APPLIED, None, None, **made)
            criteria = parsed.model_dump()
            _convert(criteria, lambda amount: amount * TWD_PER_USD)
            for condition in [*criteria["conditions"], *criteria["either"]]:
                unpaid = condition["column"] == "months_with_no_payment"
                if unpaid and condition["op"] in ("eq", "ge") and condition["value"] is not None:
                    condition["value"] = min(condition["value"], MAX_UNPAID_MONTHS)
            return TriageTurn(
                worklist.describe_cohort(criteria), "model", "",
                TriageFilter.model_validate(criteria), None, **made
            )

    error = error_for(failure) if str(failure).startswith("llm_") else LlmBadResponse(
        str(failure), context={"failure": failure}
    )
    logger.warning("triage assistant: no usable filter; using template: %s", error.log_line())
    return TriageTurn(
        TEMPLATE_NOTE, "template", TEMPLATE_NOTE, None, failure,
        **made, rejected_reply=call.text,
    )


def _convert(criteria: dict, rate) -> None:
    """Apply `rate` to every amount: the officer reads US$, the data holds TWD."""
    for condition in [*criteria.get("conditions", []), *criteria.get("either", [])]:
        if condition["column"] in MONEY_COLUMNS and condition["value"] is not None:
            condition["value"] = rate(condition["value"])


def parse(text: str) -> tuple[TriageFilter | None, str | None]:
    """(filter, None) on success, (None, None) for a deliberate null, (None, reason) on failure."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None, "triage_not_json"
    try:
        body = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None, "triage_not_json"
    if not isinstance(body, dict) or "filter" not in body:
        return None, "triage_wrong_shape"
    if body["filter"] is None:
        return None, None
    asked = body["filter"]
    # More rows than the list holds is still a valid request: show the most it can.
    if isinstance(asked, dict) and isinstance(asked.get("limit"), int):
        asked["limit"] = min(asked["limit"], COHORT_MAX)
    try:
        return TriageFilter.model_validate(asked), None
    except ValidationError:
        return None, "triage_invalid_filter"
