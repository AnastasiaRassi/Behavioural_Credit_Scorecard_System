"""Loana AI for the loan officer: questions about one customer's account.

Same model client, fact sheet and guardrails as the cardholder chat
(`assistant.py`); only the audience differs. The sheet is built from the
cardholder's reduced view, so the customer's probability is never in it. The
officer reads that in the prediction panel; the assistant explains the band, its
cut-offs and the reasons behind it.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Callable, Mapping, Sequence

from app.ai import llm_client
from app.ai.exceptions import GuardrailBlocked
from app.core.exceptions import failure_line
from app.ai.assistant import (
    MAX_HISTORY,
    TEMPLATE_NOTE,
    ChatReply,
    TurnRecord,
    check_reply,
    fact_sheet,
)
from app.ai.coaching import DISCLAIMER, build_payload
from app.ml import artifacts, worklist

logger = logging.getLogger(__name__)

# A percentage the officer types is usually the probability read off the screen. It is
# masked for the model, which would otherwise echo it and fail the number check.
TYPED_PERCENTAGE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|percent)", re.IGNORECASE)

OUT_OF_SCOPE = (
    "I'm limited to answering questions about this customer's account and the "
    "model's reasons."
)

# Recorded with every reply; bump whenever SYSTEM_PROMPT changes.
PROMPT_VERSION = "v5.4-officer"

SYSTEM_PROMPT = """You are Loana AI, an assistant in CrediTrait, a credit card prototype. You help a loan officer understand one existing customer's account.
Everything you know is in FACTS below. It comes from a risk model that estimates whether the customer's next payment will be missed, and from a simulation of next month: the smallest payment toward the current balance, made before the next statement, that would improve the rating.

FACTS describe one customer, named under "customer" with their account number. If asked who this is, give that name and account number.

Rules:
1. Tone: calm, objective and concise. Refer to "the customer", never "applicant" (the name only when asked who they are).
2. Use only the FACTS. Quote amounts exactly as written there. Never invent or estimate a number, percentage, amount, date or scenario.
3. Changes: only the steps listed under one_month_counterfactual.steps. If the steps list is empty, say plainly that no payment before the next statement, even the whole balance, clears this risk band.
4. The rating is a band. FACTS do not include this customer's own percentage; if asked what it is, say the officer can read it in the prediction panel. If asked why a risk counts as High, Medium or Low, or what a band means, answer from how_rating_bands_work: say where the band starts and how it compares with all customers.
5. Do not approve, deny or recommend a decision, promise an outcome, or say what any lender will decide. The officer decides.
6. The behavioural segment is a grouping by habits, separate from the risk band. If asked why the customer is in a segment, answer "The customer is in X because ..." using behavioural_segment.this_customer_habits, which are read from this customer's own months. Never describe habits the customer does not have. Do not mention risk, the model, or that it is "not about risk".
7. At most four short sentences, in plain everyday words a non-specialist would use. Never mention averages, scores, statuses as numbers, features or model terms; say things like "has been behind on payments most months" instead. Lead with the one or two biggest reasons.
8. You are speaking to the officer about someone else. Write in the third person ("the customer has", "their balance"); never "you" or "your" for the customer's account, even if FACTS or the question use it.
9. Questions about this customer, their account, history, segment, rating, bands, or what would lower the rating are always in scope: answer them by the rules above (for what would lower it, rule 3). Only if the question is about something else, such as lending policy or general knowledge, or asks for a detail FACTS do not hold, reply with exactly this sentence and nothing more: "{out_of_scope}"

FACTS:
{facts}"""


def answer(
    row: dict,
    messages: Sequence[Mapping[str, str]],
    stored_prediction=None,
    record: Mapping[str, float] | None = None,
    on_turn: Callable[[TurnRecord], None] | None = None,
    identity: Mapping[str, str] | None = None,
) -> ChatReply:
    """The assistant's next turn for one customer. Always returns a reply.

    `messages` is the conversation so far and must end with the officer's question.
    """
    view = worklist.cardholder_view(row, stored_prediction=stored_prediction, record=record)
    payload = build_payload(view["risk_band"], view["reasons"], record)
    sheet = fact_sheet(view, row.get("history") or [], payload)
    if identity:
        # So the officer can confirm who the assistant is talking about.
        sheet["customer"] = dict(identity)
    sheet["how_rating_bands_work"] = _band_meaning()
    segment = row.get("segment")
    if segment:
        sheet["behavioural_segment"] = {
            "name": segment.get("name"),
            "this_customer_habits": _customer_habits(row.get("history") or []),
            "note": "Groups customers by habits. Explain membership from this_customer_habits only; do not bring in the risk band.",
        }

    conversation = [{"role": m["role"], "content": m["content"]} for m in messages]
    question = conversation[-1]["content"]
    call = llm_client.chat(
        [{"role": "system", "content": SYSTEM_PROMPT.format(
            out_of_scope=OUT_OF_SCOPE, facts=json.dumps(sheet, indent=1)
        )}]
        + [_masked(message) for message in conversation[-MAX_HISTORY:]]
    )

    reply, reason, rejected, guard = None, call.failure, None, None
    if call.text is not None:
        guard = check_reply(call.text, sheet, payload)
        reason = guard.fallback_reason
        if reason is None:
            reply = ChatReply(call.text, "model", "", DISCLAIMER)
        else:
            rejected = call.text
            logger.warning(
                "officer assistant: using template: %s",
                GuardrailBlocked(reason, context={"reason": reason, "stage": "reply"}).log_line(),
            )
    if reply is None:
        fallback = _template(view, payload, sheet["how_rating_bands_work"])
        reply = ChatReply(fallback, "template", TEMPLATE_NOTE, DISCLAIMER)

    if on_turn is not None:
        _log(on_turn, row, conversation, question, reply, call, reason, rejected, guard)
    return reply


def _masked(message: dict) -> dict:
    if message["role"] != "user":
        return message
    return {**message, "content": TYPED_PERCENTAGE.sub("this level of", message["content"])}


def _band_meaning() -> dict:
    """Where each band starts and what it has meant. Model-wide, nothing about one customer."""
    config = artifacts.scoring_config()
    low = f"{config['band_edges']['low_max']:.0%}"
    high = f"{config['band_edges']['medium_max']:.0%}"
    observed = f"{config['band_report']['High']['actual_default_rate']:.0%}"
    overall = f"{config['test_default_rate']:.0%}"
    return {
        "cut_offs": (
            f"High starts at an estimated {high} risk of missing the next payment, "
            f"Medium runs from {low} to {high}, and Low is below {low}."
        ),
        "meaning": (
            "The bands compare customers with each other: High is roughly the riskiest fifth. "
            "High does not mean a missed payment is more likely than not."
        ),
        "observed": (
            f"In testing, {observed} of customers rated High missed the next payment, "
            f"against {overall} of all customers."
        ),
        "safety_check": "Repeated or current late payments can raise a Low rating to Medium.",
    }


def _customer_habits(history: Sequence[Mapping]) -> list[str]:
    """Plain-word habits read from this customer's own months, never a segment average.

    Words not digits: the number guard rejects any figure the sheet does not state.
    """
    if not history:
        return []

    facts = worklist.highlights({"history": history})
    behind = sum(1 for entry in history if entry["payment_status"] > 0)
    no_balance = sum(1 for entry in history if entry["bill_amount"] <= 0)
    billed = len(history) - no_balance
    unpaid = facts["months_with_no_payment"]
    utilisation = facts["utilisation_mean"]

    habits = [
        "has not been behind on payments" if behind == 0
        else "was behind on payments in one month" if behind == 1
        else "was behind on payments in several months",
        "had no balance to pay in most months" if no_balance * 2 > len(history)
        else "had no balance to pay in some months" if no_balance
        else "had a balance to pay every month",
    ]
    if billed:
        habits.append(
            "paid something in every month a bill was due" if unpaid == 0
            else "went without paying in some months when a bill was due"
        )
    if utilisation is not None:
        habits.append(
            "uses very little of the credit limit" if utilisation < 0.1
            else "uses a moderate share of the credit limit" if utilisation < 0.5
            else "uses most of the credit limit"
        )
    return habits


def _template(view: dict, payload, bands: dict) -> str:
    """A fixed summary of the same facts, for when the model cannot answer."""
    raising = [r["description"] for r in view["reasons"] if r["raises_risk"]]
    lowering = [r["description"] for r in view["reasons"] if not r["raises_risk"]]
    sentences = [f"The customer is rated {view['risk_band']} risk on this model.", bands["cut_offs"]]
    if raising:
        sentences.append("Raising it: " + "; ".join(raising) + ".")
    if lowering:
        sentences.append("Lowering it: " + "; ".join(lowering) + ".")
    if payload.steps:
        sentences.append("A payment that would help: " + "; ".join(payload.steps) + ".")
    return " ".join(sentences)


def _log(on_turn, row, conversation, question, reply, call, reason, rejected, guard) -> None:
    """Hand the turn to the caller's log. A failing log never costs the reply."""
    try:
        on_turn(
            TurnRecord(
                customer_id=row["customer_id"],
                turn_number=sum(1 for m in conversation if m["role"] == "user"),
                user_message=question,
                reply=reply.reply,
                source=reply.source,
                fallback_reason=reason if reply.source == "template" else None,
                rejected_reply=rejected,
                llm_model=call.model,
                prompt_version=PROMPT_VERSION,
                scoring_model_version=artifacts.scoring_config()["model_version"],
                latency_ms=call.latency_ms,
                prompt_tokens=call.prompt_tokens,
                completion_tokens=call.completion_tokens,
                grounding_passed=guard.grounding_passed if guard else None,
                claim_passed=guard.claim_passed if guard else None,
            )
        )
    except Exception as exception:
        logger.error(
            "officer assistant: could not record the chat turn: %s",
            failure_line(exception, "CHAT_TURN_NOT_RECORDED"),
            exc_info=True,
        )
