"""Top-eta% candidate selection by DTR score."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateScore:
    """Immutable scored candidate from Think@n generation."""

    index: int
    answer: str | None
    dtr_score: float
    token_count: int


@dataclass(frozen=True)
class SelectionResult:
    """Immutable result of top-eta% selection."""

    selected: list[CandidateScore]
    rejected: list[CandidateScore]
    eta_pct: int
    threshold_dtr: float


def select_top_eta(
    candidates: list[CandidateScore],
    eta_pct: int = 50,
) -> SelectionResult:
    """Select top eta% candidates by DTR score.

    Args:
        candidates: scored candidates
        eta_pct: percentage to select (1-100)

    Returns:
        SelectionResult with selected and rejected lists,
        sorted by DTR score descending.
    """
    if not candidates:
        return SelectionResult(
            selected=[],
            rejected=[],
            eta_pct=eta_pct,
            threshold_dtr=0.0,
        )

    n_select = math.ceil(eta_pct / 100.0 * len(candidates))
    n_select = max(1, min(n_select, len(candidates)))

    sorted_candidates = sorted(
        candidates, key=lambda c: c.dtr_score, reverse=True
    )
    selected = sorted_candidates[:n_select]
    rejected = sorted_candidates[n_select:]

    threshold = selected[-1].dtr_score if selected else 0.0

    return SelectionResult(
        selected=selected,
        rejected=rejected,
        eta_pct=eta_pct,
        threshold_dtr=threshold,
    )
