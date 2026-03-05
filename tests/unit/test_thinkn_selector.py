"""Unit tests for Think@n candidate selection by DTR score.

TDD: These tests are written FIRST, before implementation.
"""

from __future__ import annotations

import pytest

from think_deep.thinkn.selector import CandidateScore, select_top_eta


def _make_candidate(index: int, dtr_score: float) -> CandidateScore:
    """Helper to create a CandidateScore with minimal fields."""
    return CandidateScore(
        index=index,
        answer=f"answer_{index}",
        dtr_score=dtr_score,
        token_count=100,
    )


class TestSelectTopEta:
    """Tests for select_top_eta function."""

    def test_select_top_eta_basic(self) -> None:
        """4 candidates, eta=50% -> select top 2 by score."""
        candidates = [
            _make_candidate(0, dtr_score=0.3),
            _make_candidate(1, dtr_score=0.9),
            _make_candidate(2, dtr_score=0.5),
            _make_candidate(3, dtr_score=0.7),
        ]
        result = select_top_eta(candidates, eta_pct=50)
        assert len(result.selected) == 2
        assert len(result.rejected) == 2
        # Top 2 by DTR: index 1 (0.9) and index 3 (0.7)
        selected_indices = [c.index for c in result.selected]
        assert selected_indices == [1, 3]

    def test_select_top_eta_rounds_up(self) -> None:
        """3 candidates, eta=50% -> ceil(1.5) = 2 selected."""
        candidates = [
            _make_candidate(0, dtr_score=0.3),
            _make_candidate(1, dtr_score=0.9),
            _make_candidate(2, dtr_score=0.5),
        ]
        result = select_top_eta(candidates, eta_pct=50)
        assert len(result.selected) == 2
        assert len(result.rejected) == 1

    def test_select_top_eta_100_percent(self) -> None:
        """eta=100% -> all selected."""
        candidates = [
            _make_candidate(0, dtr_score=0.3),
            _make_candidate(1, dtr_score=0.9),
        ]
        result = select_top_eta(candidates, eta_pct=100)
        assert len(result.selected) == 2
        assert len(result.rejected) == 0

    def test_select_top_eta_preserves_order(self) -> None:
        """Selected candidates sorted by score descending."""
        candidates = [
            _make_candidate(0, dtr_score=0.5),
            _make_candidate(1, dtr_score=0.9),
            _make_candidate(2, dtr_score=0.7),
            _make_candidate(3, dtr_score=0.3),
        ]
        result = select_top_eta(candidates, eta_pct=75)
        scores = [c.dtr_score for c in result.selected]
        assert scores == sorted(scores, reverse=True)

    def test_select_top_eta_single_candidate(self) -> None:
        """1 candidate -> always selected regardless of eta."""
        candidates = [_make_candidate(0, dtr_score=0.1)]
        result = select_top_eta(candidates, eta_pct=50)
        assert len(result.selected) == 1
        assert len(result.rejected) == 0

    def test_select_top_eta_empty_candidates(self) -> None:
        """Empty candidate list returns empty selection."""
        result = select_top_eta([], eta_pct=50)
        assert len(result.selected) == 0
        assert len(result.rejected) == 0
        assert result.threshold_dtr == 0.0

    def test_select_top_eta_threshold_dtr(self) -> None:
        """threshold_dtr is the DTR score of the lowest selected candidate."""
        candidates = [
            _make_candidate(0, dtr_score=0.3),
            _make_candidate(1, dtr_score=0.9),
            _make_candidate(2, dtr_score=0.5),
            _make_candidate(3, dtr_score=0.7),
        ]
        result = select_top_eta(candidates, eta_pct=50)
        # Top 2: 0.9 and 0.7 -> threshold = 0.7
        assert result.threshold_dtr == pytest.approx(0.7)

    def test_selection_result_is_frozen(self) -> None:
        """SelectionResult should be immutable."""
        result = select_top_eta([_make_candidate(0, dtr_score=0.5)], eta_pct=100)
        with pytest.raises(AttributeError):
            result.eta_pct = 99  # type: ignore[misc]

    def test_candidate_score_is_frozen(self) -> None:
        """CandidateScore should be immutable."""
        c = _make_candidate(0, dtr_score=0.5)
        with pytest.raises(AttributeError):
            c.dtr_score = 0.9  # type: ignore[misc]
