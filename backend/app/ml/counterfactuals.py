"""Counterfactual recourse: the smallest payment next month that moves an account to a better band.

The six observed months are facts, so none of them is edited. The search adds a seventh,
simulated month instead: the window moves one month on (the oldest month drops out) and
the customer's one lever is how much they pay toward the balance they owe now. That
payment sets the new month's balance and repayment status, and the new six-month window
is scored. Advice can therefore never ask for more than is owed.

The data cannot say what the bank would do in that month, so these are assumptions:
- no new spending, interest or fees in the simulated month;
- the minimum due is `MINIMUM_SHARE` of the balance;
- paying the whole balance marks the month "paid in full";
- otherwise an account keeps its repayment status if it pays at least the minimum and
  falls one more month behind if it does not. Only paying in full clears arrears.

The credit limit is the lender's lever, not the customer's, and is never changed.

Run `python -m app.ml.counterfactuals` for a demonstration on one customer.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from app.core.money import TWD_PER_USD
from app.ml.exceptions import MissingColumns, UnknownBand
from app.ml.feature_engineering import SCORED_COLUMNS
from app.ml.scorer import CreditScorer

# Recorded beside cached advice, so text from an older method is never shown.
METHOD = "next-month-payment-v1"

MINIMUM_SHARE = 0.05

# Dataset repayment codes.
NO_BALANCE = -2
PAID_IN_FULL = -1
MAX_STATUS = 8  # the highest "months behind" the dataset records

# Payments scored in the first pass, as fractions of the balance, before narrowing down.
GRID_POINTS = 50
REFINE_STEPS = 12

# One band better is the target worth offering. Asking a High-risk account to reach
# Low in a month is advice nobody can act on.
NEXT_BAND_UP = {"High": "Medium", "Medium": "Low"}

_MONTHLY = ("PAY_", "BILL_AMT", "PAY_AMT")


@dataclass(frozen=True)
class RecourseTarget:
    """Where the customer needs to get to, as a band or an explicit probability."""

    band: str | None = "Low"
    max_probability: float | None = None

    def resolve(self, scorer: CreditScorer) -> float:
        """Highest probability that still satisfies this target."""
        if self.max_probability is not None:
            return float(self.max_probability)
        if self.band is None:
            return float(scorer.threshold)
        edges = {"Low": scorer.band_edges["low_max"], "Medium": scorer.band_edges["medium_max"]}
        if self.band not in edges:
            raise UnknownBand(f"No ceiling for band {self.band!r}; expected one of {sorted(edges)}")
        # Band membership is strict (`probability < edge`), so step just inside it.
        return float(edges[self.band]) - 1e-4


@dataclass
class Counterfactual:
    """The smallest payment that reaches the target, or the evidence that none does."""

    original_score: float  # the account as it stands
    target_score: float
    owed: float  # the latest statement balance, what the payment goes toward
    minimum_due: float
    # Smallest payment that reaches the target; None when even the whole balance does not.
    payment: float | None
    # With `payment`, or with the best payment tried when none reaches the target.
    achieved_score: float
    status_after: int
    is_feasible: bool
    original_band: str = ""
    achieved_band: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def owed(customer: Mapping[str, float]) -> float:
    return max(float(customer["BILL_AMT1"]), 0.0)


def next_status(status_now: float, balance: float, payment: float) -> int:
    """The simulated month's repayment status, under the assumptions in the module docstring."""
    if balance <= 0:
        return NO_BALANCE
    if payment >= balance:
        return PAID_IN_FULL
    behind = max(int(status_now), 0)  # "no balance", "paid in full" and revolving are all up to date
    if payment >= balance * MINIMUM_SHARE:
        return behind
    return min(behind + 1, MAX_STATUS)


def simulate(customer: Mapping[str, float], payment: float) -> dict[str, float]:
    """`customer` one month on, having paid `payment` toward the current balance."""
    record = dict(customer)
    for month in range(6, 1, -1):
        for prefix in _MONTHLY:
            record[f"{prefix}{month}"] = customer[f"{prefix}{month - 1}"]
    record["PAY_AMT1"] = float(payment)
    record["BILL_AMT1"] = float(customer["BILL_AMT1"]) - payment
    record["PAY_1"] = next_status(customer["PAY_1"], owed(customer), payment)
    return record


class CounterfactualExplainer:
    """The smallest next-month payment that moves one customer to a better band."""

    def __init__(self, scorer: CreditScorer | None = None):
        self.scorer = scorer or CreditScorer()

    def explain(self, customer: Mapping[str, float], target: RecourseTarget | None = None) -> Counterfactual:
        record = self._validated(customer)
        ceiling = (target or RecourseTarget()).resolve(self.scorer)
        balance = owed(record)

        payments = _grid(balance)
        scores = self._scores([record, *(simulate(record, payment) for payment in payments)])
        original, scores = float(scores[0]), scores[1:]
        feasible = np.flatnonzero(scores <= ceiling)

        if not len(feasible):
            best = int(np.argmin(scores))
            note = (
                "nothing is owed, so no payment can change the rating" if balance <= 0
                else "no payment up to the whole balance reaches the target"
            )
            return self._result(record, original, ceiling, None, payments[best], float(scores[best]), [note])

        first = int(feasible[0])
        if first == 0:
            return self._result(record, original, ceiling, 0.0, 0.0, float(scores[0]), ["no payment needed"])
        payment, score = self._smallest(record, payments[first - 1], payments[first], float(scores[first]), ceiling)
        return self._result(record, original, ceiling, payment, payment, score, [])

    def _smallest(
        self, record: dict, too_little: float, enough: float, score: float, ceiling: float
    ) -> tuple[float, float]:
        """Narrow the gap between a payment that falls short and one that is enough."""
        for _ in range(REFINE_STEPS):
            middle = (too_little + enough) / 2
            probability = self._score(simulate(record, middle))
            if probability <= ceiling:
                enough, score = middle, probability
            else:
                too_little = middle
        # Whole dollars, so the amount a customer reads is never short of the one checked.
        rounded = min(math.ceil(enough / TWD_PER_USD) * TWD_PER_USD, owed(record))
        if rounded != enough:
            probability = self._score(simulate(record, rounded))
            if probability <= ceiling:
                enough, score = rounded, probability
        return enough, score

    def _result(
        self, record: dict, original: float, ceiling: float, payment: float | None,
        tried: float, achieved: float, notes: list[str],
    ) -> Counterfactual:
        balance = owed(record)
        return Counterfactual(
            original_score=round(original, 4),
            target_score=round(ceiling, 4),
            owed=balance,
            minimum_due=balance * MINIMUM_SHARE,
            payment=payment,
            achieved_score=round(achieved, 4),
            status_after=next_status(record["PAY_1"], balance, tried),
            is_feasible=payment is not None,
            original_band=self.scorer.band(original),
            achieved_band=self.scorer.band(achieved),
            notes=notes,
        )

    def _scores(self, records: Sequence[Mapping[str, float]]) -> np.ndarray:
        return np.asarray(self.scorer.probabilities(pd.DataFrame(list(records))), dtype=float)

    def _score(self, record: Mapping[str, float]) -> float:
        return float(self._scores([record])[0])

    @staticmethod
    def _validated(customer: Mapping[str, float]) -> dict[str, float]:
        missing = [column for column in SCORED_COLUMNS if column not in customer]
        if missing:
            raise MissingColumns(f"Missing required columns: {missing}", context={"columns": missing})
        return dict(customer)


def _grid(balance: float) -> list[float]:
    """Nothing, the minimum, and even steps up to the whole balance, in increasing order."""
    if balance <= 0:
        return [0.0]
    steps = (balance * index / GRID_POINTS for index in range(1, GRID_POINTS + 1))
    return sorted({0.0, balance * MINIMUM_SHARE, *steps, balance})


def main() -> None:
    from app.core.money import money
    from app.ml.scorer import example_customer

    customer = dict(example_customer())
    customer.update({"PAY_1": 2, "PAY_2": 2, "PAY_3": 1, "PAY_AMT1": 0, "PAY_AMT2": 0, "BILL_AMT1": 195000})

    explainer = CounterfactualExplainer()
    for band in ("Medium", "Low"):
        result = explainer.explain(customer, RecourseTarget(band=band))
        paid = "none reaches it" if result.payment is None else money(result.payment)
        print(
            f"{result.original_band} -> {band}: owes {money(result.owed)}, smallest payment {paid}, "
            f"score {result.original_score:.1%} -> {result.achieved_score:.1%} ({result.achieved_band})"
        )


if __name__ == "__main__":
    main()
