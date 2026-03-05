"""Majority voting with deterministic tie-breaking."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class VoteResult:
    """Immutable result of a majority vote."""

    winner: str | None
    answer_counts: dict[str, int]
    total_votes: int
    valid_votes: int


def majority_vote(answers: list[str | None]) -> VoteResult:
    """Majority vote with deterministic tie-breaking.

    - Skips None answers
    - If tie, picks the answer that appeared first in the input
    - If all None, returns VoteResult with winner=None
    - Raises ValueError if answers list is empty
    """
    if not answers:
        raise ValueError("Cannot vote on empty candidate list")

    valid = [a for a in answers if a is not None]
    if not valid:
        return VoteResult(
            winner=None,
            answer_counts={},
            total_votes=len(answers),
            valid_votes=0,
        )

    counts = Counter(valid)
    max_count = max(counts.values())

    # Deterministic tie-break: first answer with max count in original order
    winner: str | None = None
    for a in valid:
        if counts[a] == max_count:
            winner = a
            break

    return VoteResult(
        winner=winner,
        answer_counts=dict(counts),
        total_votes=len(answers),
        valid_votes=len(valid),
    )
