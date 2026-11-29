"""Score the intent classifier on labelled questions: python -m app.ai.evaluate_classifier

Calls the configured model, so it needs OPENAI_API_KEY and is not part of the tests.
Questions are in classifier_questions.json. The prompt was reworded with the original
set in view, so its score on those is optimistic.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from app.ai import guardrails
from app.core.config import openai_api_key, openai_model

QUESTIONS_PATH = Path(__file__).with_name("classifier_questions.json")
# Temperature 0 is stable but not guaranteed identical, so each question is repeated.
RUNS = 3


def load_questions() -> dict[str, list[str]]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def main() -> None:
    if openai_api_key() is None:
        sys.exit("OPENAI_API_KEY is not set; the keyword fallback is not what this scores.")

    right = total = 0
    misses = []
    for expected, questions in load_questions().items():
        for question in questions:
            got = Counter()
            for _ in range(RUNS):
                verdict = guardrails.classify(question)
                if verdict.method == "keywords":
                    sys.exit(f"No usable model label ({verdict.call.failure}); rerun.")
                got[verdict.intent] += 1
            right += got[expected]
            total += RUNS
            if got[expected] < RUNS:
                misses.append(f"  {question!r}: want {expected}, got {dict(got)}")

    print(f"{openai_model()}: {right}/{total} correct")
    print("\n".join(misses))


if __name__ == "__main__":
    main()
