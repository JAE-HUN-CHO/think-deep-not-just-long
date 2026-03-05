"""Unit tests for majority voting in Think@n engine.

TDD: These tests are written FIRST, before implementation.
"""

from __future__ import annotations

import pytest

from think_deep.thinkn.voter import majority_vote


class TestMajorityVote:
    """Tests for majority_vote function."""

    def test_majority_vote_clear_winner(self) -> None:
        """Clear majority returns the most common answer."""
        result = majority_vote(["A", "A", "B"])
        assert result.winner == "A"
        assert result.answer_counts == {"A": 2, "B": 1}
        assert result.total_votes == 3
        assert result.valid_votes == 3

    def test_majority_vote_tie_uses_first(self) -> None:
        """Tie broken by first appearance in input order."""
        result = majority_vote(["A", "B"])
        assert result.winner == "A"
        assert result.answer_counts == {"A": 1, "B": 1}

    def test_majority_vote_single(self) -> None:
        """Single candidate always wins."""
        result = majority_vote(["A"])
        assert result.winner == "A"
        assert result.answer_counts == {"A": 1}
        assert result.total_votes == 1
        assert result.valid_votes == 1

    def test_majority_vote_empty_raises(self) -> None:
        """Empty list raises ValueError."""
        with pytest.raises(ValueError, match="Cannot vote on empty candidate list"):
            majority_vote([])

    def test_majority_vote_with_none_answers(self) -> None:
        """None answers are skipped; valid answers still counted."""
        result = majority_vote([None, "A", "A"])
        assert result.winner == "A"
        assert result.answer_counts == {"A": 2}
        assert result.total_votes == 3
        assert result.valid_votes == 2

    def test_majority_vote_all_none(self) -> None:
        """All None answers yield winner=None."""
        result = majority_vote([None, None])
        assert result.winner is None
        assert result.answer_counts == {}
        assert result.total_votes == 2
        assert result.valid_votes == 0

    def test_vote_result_includes_counts(self) -> None:
        """VoteResult contains accurate answer_counts mapping."""
        result = majority_vote(["A", "B", "A", "C", "B", "A"])
        assert result.answer_counts == {"A": 3, "B": 2, "C": 1}
        assert result.winner == "A"
        assert result.total_votes == 6
        assert result.valid_votes == 6

    def test_vote_result_is_frozen(self) -> None:
        """VoteResult should be immutable."""
        result = majority_vote(["A"])
        with pytest.raises(AttributeError):
            result.winner = "B"  # type: ignore[misc]

    def test_majority_vote_three_way_tie(self) -> None:
        """Three-way tie broken by first appearance."""
        result = majority_vote(["C", "B", "A"])
        assert result.winner == "C"
        assert result.answer_counts == {"C": 1, "B": 1, "A": 1}

    def test_majority_vote_none_interspersed(self) -> None:
        """None values interspersed do not affect winner determination."""
        result = majority_vote(["B", None, "A", None, "B"])
        assert result.winner == "B"
        assert result.answer_counts == {"B": 2, "A": 1}
        assert result.total_votes == 5
        assert result.valid_votes == 3
