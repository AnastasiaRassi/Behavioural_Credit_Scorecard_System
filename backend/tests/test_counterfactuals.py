"""Checks for next-month recourse.

What matters: the six observed months are never edited, the advice is *valid* (the
simulated month really scores in the target band) and it never asks for more than is owed.

Run from the backend/ directory:

    python -m pytest tests/test_counterfactuals.py
"""
import pytest

from app.ml import worklist
from app.ml.counterfactuals import (
    MINIMUM_SHARE,
    NO_BALANCE,
    PAID_IN_FULL,
    CounterfactualExplainer,
    RecourseTarget,
    next_status,
    simulate,
)
from app.ml.scorer import CreditScorer, example_customer

# Two months in arrears, nothing paid, card almost at the limit: rated High.
STRESSED = example_customer() | {
    "PAY_1": 2, "PAY_2": 2, "PAY_3": 1,
    "BILL_AMT1": 195_000, "PAY_AMT1": 0, "PAY_AMT2": 0,
}


@pytest.fixture(scope="module")
def scorer() -> CreditScorer:
    return CreditScorer()


@pytest.fixture(scope="module")
def explainer(scorer: CreditScorer) -> CounterfactualExplainer:
    return CounterfactualExplainer(scorer)


@pytest.fixture(scope="module")
def plan(explainer: CounterfactualExplainer):
    return explainer.explain(STRESSED, RecourseTarget(band="Medium"))


# --- the simulated month ------------------------------------------------------


def test_the_window_moves_one_month_on_and_keeps_the_observed_months():
    month = simulate(STRESSED, 50_000)

    for older in range(2, 7):
        for prefix in ("PAY_", "BILL_AMT", "PAY_AMT"):
            assert month[f"{prefix}{older}"] == STRESSED[f"{prefix}{older - 1}"]
    assert month["LIMIT_BAL"] == STRESSED["LIMIT_BAL"]


def test_the_payment_goes_toward_the_current_balance():
    month = simulate(STRESSED, 50_000)

    assert month["PAY_AMT1"] == 50_000
    assert month["BILL_AMT1"] == STRESSED["BILL_AMT1"] - 50_000


@pytest.mark.parametrize("status, payment, expected", [
    (2, 1_000, PAID_IN_FULL),   # the whole balance clears arrears
    (2, 100, 2),                # at least the minimum: no worse
    (2, 10, 3),                 # under the minimum: one more month behind
    (0, 100, 0),                # up to date, minimum paid: revolving
    (-1, 10, 1),                # up to date, under the minimum: falls behind
    (8, 0, 8),                  # the dataset records nothing past 8
])
def test_repayment_status_follows_the_payment(status, payment, expected):
    assert next_status(status, 1_000, payment) == expected
    assert MINIMUM_SHARE * 1_000 == 50


def test_an_account_owing_nothing_has_no_balance():
    assert next_status(3, 0, 0) == NO_BALANCE


# --- the search ---------------------------------------------------------------


def test_a_high_risk_customer_gets_a_payment(plan):
    assert plan.original_band == "High"
    assert plan.is_feasible
    assert 0 < plan.payment <= plan.owed


def test_the_payment_really_scores_in_the_target_band(plan, scorer: CreditScorer):
    month = simulate(STRESSED, plan.payment)
    assert scorer.score_one(month).probability <= plan.target_score
    assert abs(scorer.score_one(month).probability - plan.achieved_score) < 0.01


def test_paying_noticeably_less_does_not_reach_the_target(plan, scorer: CreditScorer):
    """Near-minimal: well under the suggested payment, the target is missed."""
    less = plan.payment - plan.owed / 50
    if less > 0:
        assert scorer.score_one(simulate(STRESSED, less)).probability > plan.target_score


def test_no_account_is_asked_for_more_than_it_owes(explainer: CounterfactualExplainer):
    rows = [row for row in worklist.all_rows() if row["risk_band"] == "High"][:5]
    if not rows:
        pytest.skip("no queue artifact; run: python -m app.ml.train")
    from app.ml.scorer import example_customer as base

    for row in rows:
        record = base() | {key: row[key] for key in row if key in base()}
        result = explainer.explain(record, RecourseTarget(band="Medium"))
        if result.payment is not None:
            assert result.payment <= result.owed


def test_an_unreachable_target_reports_no_payment(explainer: CounterfactualExplainer):
    result = explainer.explain(STRESSED, RecourseTarget(max_probability=0.0001))
    assert not result.is_feasible
    assert result.payment is None
    assert result.notes


# --- contract -----------------------------------------------------------------


def test_an_incomplete_customer_is_rejected(explainer: CounterfactualExplainer):
    with pytest.raises(ValueError, match="Missing required columns"):
        explainer.explain({"LIMIT_BAL": 100_000})


def test_an_unknown_target_band_is_rejected(explainer: CounterfactualExplainer):
    with pytest.raises(ValueError, match="No ceiling for band"):
        explainer.explain(STRESSED, RecourseTarget(band="Risky"))


def test_the_result_serialises_for_the_api(plan):
    assert set(plan.to_dict()) >= {"original_score", "target_score", "owed", "payment", "is_feasible"}
