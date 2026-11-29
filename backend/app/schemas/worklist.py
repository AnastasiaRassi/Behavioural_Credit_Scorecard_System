"""Shapes for the officer worklist and the cardholder's own view."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class QueueReason(BaseModel):
    """A driver of a score, as an officer sees it: with the effect size."""

    feature: str
    effect: float = Field(description="Log-odds; positive raises risk")
    description: str


class QueueRow(BaseModel):
    customer_id: str = Field(description="The customer's UUID")
    account_number: str = Field(description="The dataset's account number, as typed")
    full_name: str | None = None
    probability: float
    risk_band: str
    flagged: bool
    credit_limit: float
    current_balance: float
    last_payment: float | None
    months_in_arrears: int
    reasons: list[QueueReason]
    model_band: str | None = Field(default=None, description="Band before the consistency guard")
    guard_flags: list[str] = Field(default_factory=list)
    needs_review: bool = False


class MonthEntry(BaseModel):
    """One observed month. Positional, not dated: month 1 is the most recent."""

    month: int
    label: str
    payment_status: int
    payment_status_reading: str
    bill_amount: float
    amount_paid: float
    previous_bill: float | None = Field(
        default=None, description="The bill this month's payment settles; None for the oldest month"
    )
    utilisation: float | None = Field(
        default=None, description="None when the credit limit is zero"
    )


class Segment(BaseModel):
    label: int
    name: str


class Highlights(BaseModel):
    """Derived from the history, never stored alongside it."""

    utilisation_now: float | None = None
    utilisation_mean: float | None = None
    trajectory: str | None = Field(
        default=None, description="improving, steady or deteriorating"
    )
    months_since_full_payment: int | None = Field(
        default=None, description="None when the bill was not cleared in six months"
    )
    months_with_no_payment: int
    worst_payment_status: int | None = None


class OfficerBandDecision(BaseModel):
    """A risk level an officer set for an account, and who set it."""

    risk_band: str
    officer_name: str
    decided_at: str
    note: str


class CustomerDetail(BaseModel):
    """The dedicated customer page: a queue row plus history, segment, highlights."""

    customer_id: str = Field(description="The customer's UUID")
    account_number: str
    full_name: str | None = None
    probability: float
    risk_band: str
    flagged: bool
    credit_limit: float
    current_balance: float
    last_payment: float | None
    months_in_arrears: int
    segment: Segment | None = Field(
        default=None, description="None when segmentation has not been run"
    )
    history: list[MonthEntry]
    highlights: Highlights
    reasons: list["QueueReason"]
    model_band: str | None = Field(default=None, description="Band before the consistency guard")
    guard_flags: list[str] = Field(default_factory=list)
    needs_review: bool = False
    latest_prediction: dict | None = Field(
        default=None,
        description="Most recent score an officer ran, or None if never run",
    )
    officer_decision: "OfficerBandDecision | None" = Field(
        default=None, description="The newest risk level an officer set, or None"
    )


class QueueSummary(BaseModel):
    in_queue: int
    flagged: int
    not_flagged: int
    bands: dict[str, int]


class QueuePage(BaseModel):
    """One page of the worklist, with the totals the summary tiles need.

    `summary` describes the filtered set, `summary_all` the whole queue, so a
    screen can show "41 of 4,500" without a second request.
    """

    total: int
    offset: int
    returned: int
    threshold: float
    summary: QueueSummary
    summary_all: QueueSummary
    rows: list[QueueRow]


Column = Literal[
    "account_number", "full_name", "months_in_arrears", "trajectory", "credit_limit",
    "current_balance", "utilisation_now", "months_with_no_payment", "last_payment",
    "risk_band",
]
Operator = Literal["eq", "ne", "lt", "le", "gt", "ge", "contains", "starts_with", "ends_with"]
TEXT_COLUMNS = {"full_name", "trajectory", "risk_band"}
CHOICES = {
    "trajectory": ("improving", "steady", "deteriorating"),
    "risk_band": ("Low", "Medium", "High"),
}
ORDERING = ("lt", "le", "gt", "ge")
# Every row is drawn with its own widgets, so a page cannot be unbounded.
COHORT_MAX = 500


class Condition(BaseModel):
    """One comparison on one column. A null value means "has none"."""

    model_config = ConfigDict(extra="forbid")

    column: Column
    op: Operator
    value: int | float | str | None

    @model_validator(mode="after")
    def _value_fits_the_column(self):
        if self.value is None:
            fits = self.op in ("eq", "ne")
        elif self.column in CHOICES:
            fits = self.op in ("eq", "ne") and self.value in CHOICES[self.column]
        elif self.column in TEXT_COLUMNS:
            fits = isinstance(self.value, str) and self.op not in ORDERING
        else:
            fits = not isinstance(self.value, str) and self.op in ("eq", "ne", *ORDERING)
        if not fits:
            raise ValueError(f"{self.op} {self.value!r} does not fit {self.column}")
        return self


class TriageFilter(BaseModel):
    """Which customers to pull into view, composed from any columns.

    The only shape Loana's triage output is trusted in: anything the LLM writes
    outside these fields is discarded.
    """

    model_config = ConfigDict(extra="forbid")

    conditions: list[Condition] = Field(
        default_factory=list, max_length=20, description="All must hold"
    )
    either: list[Condition] = Field(
        default_factory=list, max_length=20, description="At least one must hold"
    )
    sort_by: Column = "months_in_arrears"
    descending: bool = True
    limit: int = Field(default=10, ge=1, le=COHORT_MAX)


class CohortRow(BaseModel):
    """A customer in a triage cohort. No score unless an officer has run one."""

    customer_id: str
    account_number: str
    full_name: str | None = None
    credit_limit: float
    current_balance: float
    last_payment: float | None
    months_in_arrears: int
    utilisation_now: float | None = None
    trajectory: str | None = None
    months_with_no_payment: int
    last_risk_band: str | None = Field(default=None, description="From the latest prediction, if any")
    last_scored_at: str | None = None


class CohortPage(BaseModel):
    description: str = Field(description="The filter in plain words")
    total: int = Field(description="Matching customers before the limit")
    rows: list[CohortRow]


class BriefingCohort(BaseModel):
    label: str
    filter: TriageFilter
    total: int = Field(description="Matching customers, unscored")


class Briefing(BaseModel):
    """Loana's opening on the officer landing: the counts."""

    text: str = Field(description="Written from the counts, never by the LLM")
    cohorts: list[BriefingCohort]


class TriageRequest(BaseModel):
    """The triage conversation so far, ending with the officer's request."""

    messages: list["ChatMessage"] = Field(min_length=1, max_length=40)
    asked_by: str | None = Field(default=None, description="Email of the officer asking, for the log")
    current_filter: TriageFilter | None = Field(
        default=None, description="The filter on the officer's screen"
    )


class TriageReply(BaseModel):
    reply: str
    source: str = Field(description="model, or template when no usable filter came back")
    note: str = ""
    filter: TriageFilter | None = None
    cohort: CohortPage | None = None


class BulkPredictRequest(BaseModel):
    customer_ids: list[str] = Field(min_length=1, max_length=10)
    scored_by: str = Field(description="Email of the officer running the predictions")


class CardholderReason(BaseModel):
    """A driver of a score, as the cardholder sees it: no effect size."""

    feature: str
    description: str
    raises_risk: bool


class CardholderMonth(BaseModel):
    """One billed month for the cardholder's chart. No probability, no effect sizes."""

    month: int
    label: str
    payment_status: int
    payment_status_reading: str
    bill_amount: float
    amount_paid: float
    previous_bill: float | None = None


class CardholderCoaching(BaseModel):
    text: str
    disclaimer: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    """The conversation so far, oldest first. Empty asks for the opening interpretation."""

    messages: list[ChatMessage] = Field(default_factory=list, max_length=40)


class ChatReply(BaseModel):
    reply: str
    source: str = Field(description="model, or template when the LLM was unavailable or its reply failed a check")
    note: str = Field(default="", description="Shown under a template reply; empty for model replies")
    disclaimer: str


class CardholderView(BaseModel):
    """Deliberately narrower than QueueRow.

    No probability and no threshold: the number is not sent, not merely hidden.
    """

    customer_id: str
    account_number: str
    predicted: bool = Field(
        description="False until a prediction is stored; then band, reasons and coaching are set"
    )
    risk_band: str | None
    needs_attention: bool
    credit_limit: float
    current_balance: float
    last_payment: float | None
    months_in_arrears: int
    reasons: list[CardholderReason]
    coaching: CardholderCoaching | None
    history: list[CardholderMonth]
    officer_decision: OfficerBandDecision | None = None


class RoleOut(BaseModel):
    role: str
    label: str
    description: str
    landing_endpoint: str
    users: int
