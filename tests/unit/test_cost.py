"""Unit tests for Think@n cost accounting."""

from __future__ import annotations

import pytest

from think_deep.thinkn.cost import compute_think_at_n_cost


class TestComputeThinkAtNCost:
    """Tests for token cost computation."""

    def test_cost_basic(self) -> None:
        """All candidates selected: total = sum of all lengths."""
        result = compute_think_at_n_cost(
            candidate_lengths=[100, 200, 300],
            selected_indices=[0, 1, 2],
            prefix_len=50,
        )
        assert result.total_tokens == 600
        assert result.full_generation_tokens == 600
        assert result.prefix_tokens == 0
        assert result.n_candidates == 3
        assert result.n_selected == 3

    def test_cost_with_prefix_selection(self) -> None:
        """Selected get full cost, rejected get prefix cost only."""
        result = compute_think_at_n_cost(
            candidate_lengths=[100, 200, 300],
            selected_indices=[0],
            prefix_len=50,
        )
        assert result.full_generation_tokens == 100
        assert result.prefix_tokens == 100  # 2 rejected * 50 prefix
        assert result.total_tokens == 200  # 100 full + 100 prefix
        assert result.n_candidates == 3
        assert result.n_selected == 1

    def test_cost_empty_candidates(self) -> None:
        """Zero candidates yields zero cost."""
        result = compute_think_at_n_cost(
            candidate_lengths=[],
            selected_indices=[],
            prefix_len=50,
        )
        assert result.total_tokens == 0
        assert result.full_generation_tokens == 0
        assert result.prefix_tokens == 0
        assert result.n_candidates == 0
        assert result.n_selected == 0

    def test_cost_all_selected(self) -> None:
        """All selected means no prefix cost."""
        result = compute_think_at_n_cost(
            candidate_lengths=[100, 200],
            selected_indices=[0, 1],
            prefix_len=50,
        )
        assert result.total_tokens == 300
        assert result.full_generation_tokens == 300
        assert result.prefix_tokens == 0

    def test_cost_none_selected(self) -> None:
        """None selected means all get prefix cost only."""
        result = compute_think_at_n_cost(
            candidate_lengths=[100, 200, 300],
            selected_indices=[],
            prefix_len=50,
        )
        assert result.total_tokens == 150  # 3 * 50
        assert result.full_generation_tokens == 0
        assert result.prefix_tokens == 150
        assert result.n_selected == 0

    def test_cost_prefix_len_larger_than_candidate(self) -> None:
        """When prefix_len exceeds candidate length, use full candidate length."""
        result = compute_think_at_n_cost(
            candidate_lengths=[30, 200],
            selected_indices=[1],
            prefix_len=50,
        )
        assert result.full_generation_tokens == 200
        assert result.prefix_tokens == 30  # min(50, 30) = 30
        assert result.total_tokens == 230

    def test_cost_breakdown_is_frozen(self) -> None:
        """CostBreakdown should be immutable."""
        result = compute_think_at_n_cost(
            candidate_lengths=[100],
            selected_indices=[0],
            prefix_len=50,
        )
        with pytest.raises(AttributeError):
            result.total_tokens = 999  # type: ignore[misc]
