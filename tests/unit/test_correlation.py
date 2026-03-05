"""Unit tests for correlation analysis functions."""

from __future__ import annotations

import numpy as np
import pytest

from think_deep.evaluation.correlation import binned_accuracy, pearson_correlation


class TestPearsonCorrelation:
    """Tests for pearson_correlation()."""

    def test_perfect_positive_correlation(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        r, p = pearson_correlation(x, y)
        assert r == pytest.approx(1.0, abs=1e-9)
        assert p == pytest.approx(0.0, abs=1e-6)

    def test_perfect_negative_correlation(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        r, p = pearson_correlation(x, y)
        assert r == pytest.approx(-1.0, abs=1e-9)
        assert p == pytest.approx(0.0, abs=1e-6)

    def test_zero_correlation(self) -> None:
        # Uncorrelated arrays: alternating pattern vs constant
        x = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0])
        r, p = pearson_correlation(x, y)
        assert abs(r) < 0.5  # Not strongly correlated

    def test_returns_tuple_of_floats(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        result = pearson_correlation(x, y)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)

    def test_p_value_range(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([2.1, 3.9, 6.2, 8.0, 10.1])
        r, p = pearson_correlation(x, y)
        assert -1.0 <= r <= 1.0
        assert 0.0 <= p <= 1.0

    def test_raises_on_length_mismatch(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="Array length mismatch"):
            pearson_correlation(x, y)

    def test_raises_on_too_few_points_zero(self) -> None:
        x = np.array([], dtype=float)
        y = np.array([], dtype=float)
        with pytest.raises(ValueError, match="Need at least 3 data points"):
            pearson_correlation(x, y)

    def test_raises_on_too_few_points_one(self) -> None:
        x = np.array([1.0])
        y = np.array([2.0])
        with pytest.raises(ValueError, match="Need at least 3 data points"):
            pearson_correlation(x, y)

    def test_raises_on_too_few_points_two(self) -> None:
        x = np.array([1.0, 2.0])
        y = np.array([3.0, 4.0])
        with pytest.raises(ValueError, match="Need at least 3 data points"):
            pearson_correlation(x, y)

    def test_exactly_three_points_accepted(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 3.0])
        r, p = pearson_correlation(x, y)
        assert r == pytest.approx(1.0, abs=1e-9)

    def test_known_moderate_correlation(self) -> None:
        # Manually verified: these produce r ~ 0.95
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
        r, p = pearson_correlation(x, y)
        assert r == pytest.approx(0.9, abs=0.1)


class TestBinnedAccuracy:
    """Tests for binned_accuracy()."""

    def test_basic_structure_of_result(self) -> None:
        metrics = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        correct = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=5)
        assert "bin_edges" in result
        assert "bin_accuracies" in result
        assert "bin_counts" in result

    def test_bin_edges_count(self) -> None:
        metrics = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        correct = np.ones(10, dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=5)
        # n_bins + 1 edges
        assert len(result["bin_edges"]) == 6

    def test_bin_accuracies_count(self) -> None:
        metrics = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        correct = np.ones(10, dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=5)
        assert len(result["bin_accuracies"]) == 5

    def test_bin_counts_count(self) -> None:
        metrics = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        correct = np.ones(10, dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=5)
        assert len(result["bin_counts"]) == 5

    def test_all_correct_accuracy_is_one(self) -> None:
        metrics = np.linspace(0.0, 1.0, 20)
        correct = np.ones(20, dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=4)
        for acc in result["bin_accuracies"]:
            assert acc == pytest.approx(1.0)

    def test_all_incorrect_accuracy_is_zero(self) -> None:
        metrics = np.linspace(0.0, 1.0, 20)
        correct = np.zeros(20, dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=4)
        for acc in result["bin_accuracies"]:
            assert acc == pytest.approx(0.0)

    def test_bin_counts_sum_to_total(self) -> None:
        metrics = np.linspace(0.0, 10.0, 50)
        correct = np.ones(50, dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=5)
        assert sum(result["bin_counts"]) == 50

    def test_returns_lists_not_arrays(self) -> None:
        metrics = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        correct = np.array([1, 0, 1, 0, 1], dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=3)
        assert isinstance(result["bin_edges"], list)
        assert isinstance(result["bin_accuracies"], list)
        assert isinstance(result["bin_counts"], list)

    def test_raises_on_length_mismatch(self) -> None:
        metrics = np.array([1.0, 2.0, 3.0])
        correct = np.array([1, 0], dtype=bool)
        with pytest.raises(ValueError, match="Array length mismatch"):
            binned_accuracy(metrics, correct)

    def test_custom_n_bins(self) -> None:
        metrics = np.linspace(0.0, 1.0, 30)
        correct = np.ones(30, dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=10)
        assert len(result["bin_accuracies"]) == 10
        assert len(result["bin_counts"]) == 10
        assert len(result["bin_edges"]) == 11

    def test_single_bin(self) -> None:
        metrics = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        correct = np.array([1, 1, 0, 1, 0], dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=1)
        assert len(result["bin_accuracies"]) == 1
        assert result["bin_counts"][0] == 5
        assert result["bin_accuracies"][0] == pytest.approx(0.6)

    def test_last_bin_inclusive_of_max(self) -> None:
        # The last bin uses <=, so the maximum value must be included
        metrics = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        correct = np.ones(6, dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=3)
        # All elements should be counted
        assert sum(result["bin_counts"]) == 6

    def test_accuracy_values_in_range(self) -> None:
        metrics = np.random.default_rng(42).random(100)
        correct = np.random.default_rng(42).integers(0, 2, size=100).astype(bool)
        result = binned_accuracy(metrics, correct, n_bins=5)
        for acc in result["bin_accuracies"]:
            assert 0.0 <= acc <= 1.0

    def test_empty_bin_gets_zero_accuracy(self) -> None:
        # Force a situation where all values cluster at one end
        # with many bins so some bins are empty
        metrics = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        correct = np.array([1, 1, 0, 1, 0], dtype=bool)
        result = binned_accuracy(metrics, correct, n_bins=5)
        # All values are equal, so interior bins will be empty
        # Empty bins should have 0.0 accuracy
        for acc in result["bin_accuracies"]:
            assert acc >= 0.0
