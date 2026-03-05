"""Token cost accounting for Think@n selection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostBreakdown:
    """Immutable breakdown of token costs for a Think@n run."""

    total_tokens: int
    full_generation_tokens: int
    prefix_tokens: int
    n_candidates: int
    n_selected: int


def compute_think_at_n_cost(
    candidate_lengths: list[int],
    selected_indices: list[int],
    prefix_len: int = 50,
) -> CostBreakdown:
    """Compute token cost for Think@n.

    Selected candidates: full length.
    Rejected candidates: prefix_len tokens only (capped at actual length).
    """
    if not candidate_lengths:
        return CostBreakdown(
            total_tokens=0,
            full_generation_tokens=0,
            prefix_tokens=0,
            n_candidates=0,
            n_selected=0,
        )

    selected_set = frozenset(selected_indices)
    full_tokens = 0
    prefix_tokens = 0

    for i, length in enumerate(candidate_lengths):
        if i in selected_set:
            full_tokens += length
        else:
            prefix_tokens += min(prefix_len, length)

    return CostBreakdown(
        total_tokens=full_tokens + prefix_tokens,
        full_generation_tokens=full_tokens,
        prefix_tokens=prefix_tokens,
        n_candidates=len(candidate_lengths),
        n_selected=len(selected_indices),
    )
