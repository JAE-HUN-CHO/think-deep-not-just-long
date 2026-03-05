"""Unit tests for Think@n DTR and prefix-DTR scoring.

Tests use mocked analysis pipeline functions (settling_depth, sequence_dtr,
classify_deep_thinking) to isolate scorer logic from the underlying math.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from think_deep.thinkn.scorer import DTRScore, score_full_dtr, score_prefix_dtr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MODULE = "think_deep.analysis.dtr"


def _make_layer_distances(num_tokens: int, num_layers: int, fill: float = 0.3) -> np.ndarray:
    """Return a (num_tokens, num_layers) array filled with a constant value."""
    return np.full((num_tokens, num_layers), fill)


# ---------------------------------------------------------------------------
# DTRScore dataclass
# ---------------------------------------------------------------------------


class TestDTRScore:
    """Tests for the DTRScore frozen dataclass."""

    def test_dtr_score_construction(self) -> None:
        """DTRScore should store all fields correctly."""
        score = DTRScore(dtr=0.75, num_deep_tokens=3, total_tokens=4, settling_depths=[8, 9, 7, 9])
        assert score.dtr == pytest.approx(0.75)
        assert score.num_deep_tokens == 3
        assert score.total_tokens == 4
        assert score.settling_depths == [8, 9, 7, 9]

    def test_dtr_score_is_frozen(self) -> None:
        """DTRScore must be immutable."""
        score = DTRScore(dtr=0.5, num_deep_tokens=1, total_tokens=2, settling_depths=[5, 3])
        with pytest.raises(AttributeError):
            score.dtr = 0.9  # type: ignore[misc]

    def test_dtr_score_zero_values(self) -> None:
        """DTRScore with all-zero values is valid."""
        score = DTRScore(dtr=0.0, num_deep_tokens=0, total_tokens=0, settling_depths=[])
        assert score.dtr == 0.0
        assert score.settling_depths == []


# ---------------------------------------------------------------------------
# score_full_dtr
# ---------------------------------------------------------------------------


class TestScoreFullDtr:
    """Tests for score_full_dtr."""

    def test_basic_all_deep(self) -> None:
        """When every token's settling_depth is above threshold, DTR=1.0 and all are deep."""
        num_tokens = 5
        num_layers = 10
        # settling_depth always returns 9 (above ceil(0.85*10)=9 threshold => deep)
        with (
            patch(f"{_MODULE}.settling_depth", return_value=9) as mock_sd,
            patch(f"{_MODULE}.sequence_dtr", return_value=1.0) as mock_sdtr,
            patch(f"{_MODULE}.classify_deep_thinking", return_value=True) as mock_cdt,
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_full_dtr(distances, num_layers)

        assert isinstance(result, DTRScore)
        assert result.dtr == pytest.approx(1.0)
        assert result.num_deep_tokens == num_tokens
        assert result.total_tokens == num_tokens
        assert result.settling_depths == [9] * num_tokens

        # settling_depth called once per token
        assert mock_sd.call_count == num_tokens
        # sequence_dtr and classify_deep_thinking called once each (after loop)
        mock_sdtr.assert_called_once()
        assert mock_cdt.call_count == num_tokens

    def test_basic_none_deep(self) -> None:
        """When no token is deep-thinking, num_deep_tokens=0 and DTR=0.0."""
        num_tokens = 4
        num_layers = 10
        with (
            patch(f"{_MODULE}.settling_depth", return_value=3),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.0),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=False),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_full_dtr(distances, num_layers)

        assert result.dtr == pytest.approx(0.0)
        assert result.num_deep_tokens == 0
        assert result.total_tokens == num_tokens
        assert result.settling_depths == [3] * num_tokens

    def test_mixed_deep_tokens(self) -> None:
        """Mixed deep/shallow tokens produce correct num_deep_tokens count."""
        num_tokens = 6
        num_layers = 10
        # Alternate True/False
        classify_side_effects = [True, False, True, False, True, False]
        with (
            patch(f"{_MODULE}.settling_depth", return_value=5),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.5),
            patch(
                f"{_MODULE}.classify_deep_thinking",
                side_effect=classify_side_effects,
            ),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_full_dtr(distances, num_layers)

        assert result.num_deep_tokens == 3
        assert result.dtr == pytest.approx(0.5)
        assert result.total_tokens == num_tokens

    def test_settling_depths_list_built_correctly(self) -> None:
        """settling_depths list contains one entry per token."""
        num_tokens = 3
        num_layers = 8
        depths_returned = [7, 4, 6]
        with (
            patch(f"{_MODULE}.settling_depth", side_effect=depths_returned),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.33),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=False),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_full_dtr(distances, num_layers)

        assert result.settling_depths == depths_returned

    def test_settling_depth_called_with_correct_row(self) -> None:
        """settling_depth receives the per-token distance row and gamma."""
        num_tokens = 2
        num_layers = 4
        distances = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]])
        gamma = 0.4

        calls_received = []

        def capture_sd(row: np.ndarray, gamma: float) -> int:
            calls_received.append((row.tolist(), gamma))
            return 2

        with (
            patch(f"{_MODULE}.settling_depth", side_effect=capture_sd),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.0),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=False),
        ):
            score_full_dtr(distances, num_layers, gamma=gamma)

        assert len(calls_received) == 2
        assert calls_received[0] == ([0.1, 0.2, 0.3, 0.4], gamma)
        assert calls_received[1] == ([0.5, 0.6, 0.7, 0.8], gamma)

    def test_sequence_dtr_called_with_depths_array(self) -> None:
        """sequence_dtr receives an ndarray of settling depths and num_layers."""
        num_tokens = 3
        num_layers = 10
        rho = 0.9
        depths_returned = [8, 9, 7]
        sdtr_calls = []

        def capture_sdtr(depths: np.ndarray, nl: int, rho: float) -> float:
            sdtr_calls.append((depths.tolist(), nl, rho))
            return 0.66

        with (
            patch(f"{_MODULE}.settling_depth", side_effect=depths_returned),
            patch(f"{_MODULE}.sequence_dtr", side_effect=capture_sdtr),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=True),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            score_full_dtr(distances, num_layers, rho=rho)

        assert len(sdtr_calls) == 1
        assert sdtr_calls[0][0] == depths_returned
        assert sdtr_calls[0][1] == num_layers
        assert sdtr_calls[0][2] == pytest.approx(rho)

    def test_custom_gamma_and_rho_forwarded(self) -> None:
        """Custom gamma and rho values are forwarded to the analysis functions."""
        num_tokens = 2
        num_layers = 20
        gamma = 0.3
        rho = 0.7

        sd_calls = []
        cdt_calls = []

        def capture_sd(row, gamma):
            sd_calls.append(gamma)
            return 14

        def capture_cdt(settling, nl, rho):
            cdt_calls.append(rho)
            return True

        with (
            patch(f"{_MODULE}.settling_depth", side_effect=capture_sd),
            patch(f"{_MODULE}.sequence_dtr", return_value=1.0),
            patch(f"{_MODULE}.classify_deep_thinking", side_effect=capture_cdt),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            score_full_dtr(distances, num_layers, gamma=gamma, rho=rho)

        assert all(g == pytest.approx(gamma) for g in sd_calls)
        assert all(r == pytest.approx(rho) for r in cdt_calls)

    def test_single_token(self) -> None:
        """Single-token input (1, num_layers) is handled correctly."""
        num_layers = 8
        with (
            patch(f"{_MODULE}.settling_depth", return_value=6),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.0),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=False),
        ):
            distances = _make_layer_distances(1, num_layers)
            result = score_full_dtr(distances, num_layers)

        assert result.total_tokens == 1
        assert len(result.settling_depths) == 1

    def test_returns_dtr_score_dataclass(self) -> None:
        """Return value is always a DTRScore instance."""
        with (
            patch(f"{_MODULE}.settling_depth", return_value=5),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.5),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=True),
        ):
            distances = _make_layer_distances(4, 10)
            result = score_full_dtr(distances, 10)

        assert isinstance(result, DTRScore)

    def test_default_gamma_and_rho(self) -> None:
        """Default gamma=0.5 and rho=0.85 are passed when not specified."""
        sd_gammas = []
        cdt_rhos = []

        def capture_sd(row, gamma):
            sd_gammas.append(gamma)
            return 7

        def capture_cdt(settling, nl, rho):
            cdt_rhos.append(rho)
            return False

        with (
            patch(f"{_MODULE}.settling_depth", side_effect=capture_sd),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.0),
            patch(f"{_MODULE}.classify_deep_thinking", side_effect=capture_cdt),
        ):
            distances = _make_layer_distances(3, 10)
            score_full_dtr(distances, 10)

        assert all(g == pytest.approx(0.5) for g in sd_gammas)
        assert all(r == pytest.approx(0.85) for r in cdt_rhos)


# ---------------------------------------------------------------------------
# score_prefix_dtr
# ---------------------------------------------------------------------------


class TestScorePrefixDtr:
    """Tests for score_prefix_dtr."""

    def test_prefix_shorter_than_sequence(self) -> None:
        """When prefix_len < num_tokens, only the first prefix_len rows are used."""
        num_tokens = 20
        num_layers = 10
        prefix_len = 5

        rows_seen: list[int] = []

        def capture_sd(row, gamma):
            rows_seen.append(1)
            return 5

        with (
            patch(f"{_MODULE}.settling_depth", side_effect=capture_sd),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.5),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=False),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_prefix_dtr(distances, num_layers, prefix_len=prefix_len)

        # settling_depth should only have been called prefix_len times
        assert len(rows_seen) == prefix_len
        assert result.total_tokens == prefix_len

    def test_prefix_longer_than_sequence(self) -> None:
        """When prefix_len > num_tokens, all tokens are used (clamped)."""
        num_tokens = 3
        num_layers = 10
        prefix_len = 100

        with (
            patch(f"{_MODULE}.settling_depth", return_value=8),
            patch(f"{_MODULE}.sequence_dtr", return_value=1.0),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=True),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_prefix_dtr(distances, num_layers, prefix_len=prefix_len)

        assert result.total_tokens == num_tokens

    def test_prefix_equal_to_sequence_length(self) -> None:
        """When prefix_len == num_tokens, all tokens are used."""
        num_tokens = 10
        num_layers = 8
        prefix_len = 10

        with (
            patch(f"{_MODULE}.settling_depth", return_value=6),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.8),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=True),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_prefix_dtr(distances, num_layers, prefix_len=prefix_len)

        assert result.total_tokens == num_tokens

    def test_prefix_of_one(self) -> None:
        """prefix_len=1 uses only the very first token."""
        num_tokens = 20
        num_layers = 10

        with (
            patch(f"{_MODULE}.settling_depth", return_value=9),
            patch(f"{_MODULE}.sequence_dtr", return_value=1.0),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=True),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_prefix_dtr(distances, num_layers, prefix_len=1)

        assert result.total_tokens == 1
        assert len(result.settling_depths) == 1

    def test_default_prefix_len_is_50(self) -> None:
        """Default prefix_len=50 is used when not specified."""
        num_tokens = 200
        num_layers = 10

        call_count = []

        def capture_sd(row, gamma):
            call_count.append(1)
            return 5

        with (
            patch(f"{_MODULE}.settling_depth", side_effect=capture_sd),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.0),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=False),
        ):
            distances = _make_layer_distances(num_tokens, num_layers)
            result = score_prefix_dtr(distances, num_layers)

        assert len(call_count) == 50
        assert result.total_tokens == 50

    def test_prefix_slices_correct_rows(self) -> None:
        """The first prefix_len rows of layer_distances are passed to score_full_dtr."""
        num_tokens = 5
        num_layers = 3
        prefix_len = 2
        # Each token row has a distinct pattern so we can verify the slice
        distances = np.arange(num_tokens * num_layers, dtype=float).reshape(num_tokens, num_layers)
        expected_prefix = distances[:prefix_len]

        received_rows = []

        def capture_sd(row, gamma):
            received_rows.append(row.tolist())
            return 2

        with (
            patch(f"{_MODULE}.settling_depth", side_effect=capture_sd),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.0),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=False),
        ):
            score_prefix_dtr(distances, num_layers, prefix_len=prefix_len)

        assert len(received_rows) == prefix_len
        for i, row in enumerate(received_rows):
            assert row == expected_prefix[i].tolist()

    def test_returns_dtr_score_dataclass(self) -> None:
        """Return value is a DTRScore instance."""
        with (
            patch(f"{_MODULE}.settling_depth", return_value=5),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.5),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=True),
        ):
            distances = _make_layer_distances(10, 8)
            result = score_prefix_dtr(distances, 8, prefix_len=5)

        assert isinstance(result, DTRScore)

    def test_gamma_rho_forwarded_to_full_dtr(self) -> None:
        """Custom gamma and rho are passed through to the underlying score_full_dtr."""
        gamma = 0.2
        rho = 0.6
        sd_gammas = []
        cdt_rhos = []

        def capture_sd(row, gamma):
            sd_gammas.append(gamma)
            return 5

        def capture_cdt(settling, nl, rho):
            cdt_rhos.append(rho)
            return False

        with (
            patch(f"{_MODULE}.settling_depth", side_effect=capture_sd),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.0),
            patch(f"{_MODULE}.classify_deep_thinking", side_effect=capture_cdt),
        ):
            distances = _make_layer_distances(10, 8)
            score_prefix_dtr(distances, 8, prefix_len=5, gamma=gamma, rho=rho)

        assert all(g == pytest.approx(gamma) for g in sd_gammas)
        assert all(r == pytest.approx(rho) for r in cdt_rhos)

    def test_single_token_sequence(self) -> None:
        """Single-token sequence with any prefix_len produces total_tokens=1."""
        with (
            patch(f"{_MODULE}.settling_depth", return_value=4),
            patch(f"{_MODULE}.sequence_dtr", return_value=0.0),
            patch(f"{_MODULE}.classify_deep_thinking", return_value=False),
        ):
            distances = _make_layer_distances(1, 6)
            result = score_prefix_dtr(distances, 6, prefix_len=50)

        assert result.total_tokens == 1

    def test_full_dtr_and_prefix_dtr_agree_when_prefix_covers_all(self) -> None:
        """score_prefix_dtr with prefix_len >= num_tokens equals score_full_dtr result."""
        num_tokens = 8
        num_layers = 10

        # Use real functions (no mocks) to verify mathematical equivalence
        rng = np.random.default_rng(0)
        distances = rng.random((num_tokens, num_layers))

        full = score_full_dtr(distances, num_layers)
        prefix = score_prefix_dtr(distances, num_layers, prefix_len=num_tokens)

        assert full.dtr == pytest.approx(prefix.dtr)
        assert full.num_deep_tokens == prefix.num_deep_tokens
        assert full.total_tokens == prefix.total_tokens
        assert full.settling_depths == prefix.settling_depths
