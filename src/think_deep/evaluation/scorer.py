"""Scoring: parse model output, compare to expected answer, compute accuracy."""

from __future__ import annotations

from dataclasses import dataclass

from think_deep.evaluation.parsers import answers_equal, parse_answer


@dataclass(frozen=True)
class ScoreResult:
    """Immutable result of scoring a single response."""

    predicted: str | None
    expected: str
    correct: bool
    raw_output: str


def score_response(output: str, expected: str) -> ScoreResult:
    """Parse output, compare to expected answer."""
    predicted = parse_answer(output)
    correct = answers_equal(predicted, expected) if predicted is not None else False
    return ScoreResult(
        predicted=predicted,
        expected=expected,
        correct=correct,
        raw_output=output,
    )


def accuracy(results: list[ScoreResult]) -> float:
    """Calculate accuracy from list of score results.

    Returns 0.0 if results list is empty.
    """
    if not results:
        return 0.0
    n_correct = sum(1 for r in results if r.correct)
    return n_correct / len(results)
