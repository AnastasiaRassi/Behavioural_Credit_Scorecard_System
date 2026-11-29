"""HTTP client for the backend. The frontend reads nothing from disk.

Reading `artifacts/` directly would let a screen hold data its role is not
entitled to and merely decline to draw it: the cardholder's probability would
still be one devtools panel away. The API decides what each role is sent, so the
frontend asks for it.

Shapes are adapted here rather than in the tabs, so the screens keep one vocabulary
whichever endpoint feeds them. Screens call `api.<name>`; the submodules split the
surface by who reads it, and this file re-exports it flat.
"""
from .accounts import edit_profile, resume, roles, sign_in, users
from .cardholders import (
    cardholder, cardholder_thread, chat, recourse, report_issue, request_prediction,
    request_review,
)
from .client import guard
from .engineer import (
    config, cost_curves, drift, explain, fairness, fairness_verdict, four_fifths, health,
    importance, nearest_sweep_row, performance, registry, segments, sweep,
)
from .exceptions import ApiError, ServiceUnavailable, SignInRejected, UNREACHABLE
from .officer import (
    approve_review, briefing, cohort, customer_detail, decide, decisions, officer_chat,
    predict, predict_selected, reject_review, review_requests, search_customers, thread,
    triage,
)
