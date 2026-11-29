"""Empty stored predictions, so the Risk Prediction page starts blank again.

    python -m app.db.reset_predictions                 every customer
    python -m app.db.reset_predictions 123 456         these account numbers only
    python -m app.db.reset_predictions --yes           no confirmation prompt

Decisions and observed outcomes point at a prediction row, so they are deleted
with it. Customers, review messages and the chat log are left alone.
"""
import argparse

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.database import session_scope
from app.db.models import Customer, Decision, ObservedOutcome, Prediction


def _targets(account_numbers: list[str]):
    """A subquery of the prediction ids in scope."""
    query = select(Prediction.id)
    if account_numbers:
        query = query.join(Customer, Prediction.subject_customer_id == Customer.id).where(
            Customer.account_number.in_(account_numbers)
        )
    return query


def count(session: Session, account_numbers: list[str]) -> dict[str, int]:
    """How many rows `clear` would delete."""
    targets = _targets(account_numbers)
    return {
        name: session.scalar(select(func.count()).select_from(model).where(column.in_(targets)))
        for name, model, column in (
            ("predictions", Prediction, Prediction.id),
            ("decisions", Decision, Decision.prediction_id),
            ("observed outcomes", ObservedOutcome, ObservedOutcome.prediction_id),
        )
    }


def clear(session: Session, account_numbers: list[str]) -> None:
    """Delete the predictions and what hangs off them; an empty list means everyone."""
    targets = _targets(account_numbers)
    # Children first: their foreign keys to prediction do not cascade.
    for model, column in (
        (Decision, Decision.prediction_id),
        (ObservedOutcome, ObservedOutcome.prediction_id),
        (Prediction, Prediction.id),
    ):
        session.execute(
            delete(model).where(column.in_(targets)),
            execution_options={"synchronize_session": False},
        )


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Empty stored predictions.")
    parser.add_argument("account_numbers", nargs="*", help="default: every customer")
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    options = parser.parse_args(arguments)

    with session_scope() as session:
        found = count(session, options.account_numbers)
        summary = ", ".join(f"{number} {name}" for name, number in found.items())
        if not found["predictions"]:
            print("Nothing to delete: no stored predictions.")
            return
        print(f"This permanently deletes {summary}.")
        if not options.yes and input("Type yes to continue: ").strip().lower() != "yes":
            print("Nothing deleted.")
            return
        clear(session, options.account_numbers)
    print("Done. Refresh the dashboard to see the empty state.")


if __name__ == "__main__":
    main()
