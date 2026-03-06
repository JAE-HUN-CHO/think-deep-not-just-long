"""Tests for baseline metrics module.

TDD: These tests are written FIRST, before implementation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from think_deep.analysis.baselines import (
    avg_log_prob,
    neg_entropy,
    neg_perplexity,
    reverse_token_count,
    self_certainty,
    token_count,
)

# ---------------------------------------------------------------------------
# avg_log_prob tests
# ---------------------------------------------------------------------------


class TestAvgLogProb:
    """Tests for avg_log_prob."""

    def test_avg_log_prob_uniform(self) -> None:
        """Uniform distribution over V tokens => avg log prob = log(1/V)."""
        v = 10
        log_probs = np.full(5, math.log(1.0 / v))
        result = avg_log_prob(log_probs)
        assert result == pytest.approx(math.log(1.0 / v), abs=1e-12)

    def test_avg_log_prob_mixed(self) -> None:
        """Average of diverse log probabilities."""
        log_probs = np.array([math.log(0.9), math.log(0.1), math.log(0.5)])
        expected = np.mean(log_probs)
        result = avg_log_prob(log_probs)
        assert result == pytest.approx(expected, abs=1e-12)

    def test_avg_log_prob_single(self) -> None:
        """Single token."""
        log_probs = np.array([math.log(0.5)])
        assert avg_log_prob(log_probs) == pytest.approx(math.log(0.5), abs=1e-12)

    def test_avg_log_prob_empty(self) -> None:
        """Empty array => 0.0 (or handle gracefully)."""
        result = avg_log_prob(np.array([]))
        assert result == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# neg_perplexity tests
# ---------------------------------------------------------------------------


class TestNegPerplexity:
    """Tests for neg_perplexity."""

    def test_neg_perplexity_range(self) -> None:
        """neg_perplexity is always negative (since perplexity >= 1 for valid probs)."""
        log_probs = np.array([math.log(0.5), math.log(0.3), math.log(0.8)])
        result = neg_perplexity(log_probs)
        assert result < 0.0

    def test_neg_perplexity_perfect_prediction(self) -> None:
        """Perfect prediction (log_prob = 0) => perplexity = 1 => neg_perp = -1."""
        log_probs = np.array([0.0, 0.0, 0.0])
        result = neg_perplexity(log_probs)
        assert result == pytest.approx(-1.0, abs=1e-12)

    def test_neg_perplexity_formula(self) -> None:
        """Verify: neg_perplexity = -exp(-mean(log_probs))."""
        log_probs = np.array([math.log(0.5), math.log(0.25)])
        expected = -math.exp(-np.mean(log_probs))
        result = neg_perplexity(log_probs)
        assert result == pytest.approx(expected, abs=1e-12)

    def test_neg_perplexity_higher_is_better(self) -> None:
        """Higher (less negative) neg_perplexity => better predictions."""
        good_log_probs = np.array([math.log(0.9), math.log(0.8)])
        bad_log_probs = np.array([math.log(0.1), math.log(0.2)])
        assert neg_perplexity(good_log_probs) > neg_perplexity(bad_log_probs)

    def test_neg_perplexity_empty(self) -> None:
        """Empty array => 0.0."""
        result = neg_perplexity(np.array([]))
        assert result == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# neg_entropy tests
# ---------------------------------------------------------------------------


class TestNegEntropy:
    """Tests for neg_entropy."""

    def test_neg_entropy_deterministic(self) -> None:
        """One-hot distribution => entropy = 0 => neg_entropy = 0."""
        # Single token with one-hot distribution
        dists = np.array([[1.0, 0.0, 0.0]])
        result = neg_entropy(dists)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_neg_entropy_uniform(self) -> None:
        """Uniform distribution => entropy = ln(V) => neg_entropy = -ln(V)."""
        v = 4
        dists = np.array([[0.25, 0.25, 0.25, 0.25]])
        result = neg_entropy(dists)
        assert result == pytest.approx(-math.log(v), abs=1e-10)

    def test_neg_entropy_always_nonpositive(self) -> None:
        """neg_entropy is always <= 0."""
        dists = np.array([
            [0.7, 0.2, 0.1],
            [0.5, 0.3, 0.2],
            [0.9, 0.05, 0.05],
        ])
        result = neg_entropy(dists)
        assert result <= 1e-12

    def test_neg_entropy_multiple_tokens(self) -> None:
        """Average neg_entropy over multiple tokens."""
        dists = np.array([
            [1.0, 0.0, 0.0],  # entropy = 0
            [1.0 / 3, 1.0 / 3, 1.0 / 3],  # entropy = ln(3)
        ])
        expected = -(0.0 + math.log(3)) / 2.0
        result = neg_entropy(dists)
        assert result == pytest.approx(expected, abs=1e-10)

    def test_neg_entropy_empty(self) -> None:
        """Empty distributions => 0.0."""
        dists = np.empty((0, 3))
        result = neg_entropy(dists)
        assert result == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# self_certainty tests
# ---------------------------------------------------------------------------


class TestSelfCertainty:
    """Tests for self_certainty (mean KL(uniform || p_t))."""

    def test_self_certainty_uniform_is_zero(self) -> None:
        """KL(uniform || uniform) = 0 => self_certainty = 0."""
        v = 4
        dists = np.full((3, v), 1.0 / v)
        result = self_certainty(dists)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_self_certainty_peaked_is_positive(self) -> None:
        """Peaked distribution => KL(uniform || peaked) > 0."""
        dists = np.array([[0.97, 0.01, 0.01, 0.01]])
        result = self_certainty(dists)
        assert result > 0.0

    def test_self_certainty_known_value(self) -> None:
        """Verify against hand-calculated KL(uniform || p).

        V=4, uniform = [0.25, 0.25, 0.25, 0.25]
        p = [0.7, 0.1, 0.1, 0.1]
        KL(uniform || p) = sum(uniform[i] * ln(uniform[i]/p[i]))
                         = 0.25*ln(0.25/0.7) + 3*0.25*ln(0.25/0.1)
                         = 0.25*ln(5/14) + 0.75*ln(5/2)
                         = 0.25*(-1.0296) + 0.75*(0.9163)
                         = -0.2574 + 0.6872 = 0.4298
        """
        dists = np.array([[0.7, 0.1, 0.1, 0.1]])
        v = 4
        uniform = np.full(v, 1.0 / v)
        p = dists[0]
        expected_kl = np.sum(uniform * np.log(uniform / p))
        result = self_certainty(dists)
        assert result == pytest.approx(expected_kl, abs=1e-8)

    def test_self_certainty_multiple_tokens(self) -> None:
        """Average over multiple token distributions."""
        dists = np.array([
            [0.25, 0.25, 0.25, 0.25],  # KL = 0
            [0.7, 0.1, 0.1, 0.1],      # KL > 0
        ])
        v = 4
        uniform = np.full(v, 1.0 / v)
        kl_0 = np.sum(uniform * np.log(uniform / dists[0]))
        kl_1 = np.sum(uniform * np.log(uniform / dists[1]))
        expected = (kl_0 + kl_1) / 2.0
        result = self_certainty(dists)
        assert result == pytest.approx(expected, abs=1e-8)

    def test_self_certainty_empty(self) -> None:
        """Empty distributions => 0.0."""
        dists = np.empty((0, 4))
        result = self_certainty(dists)
        assert result == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# token_count tests
# ---------------------------------------------------------------------------


class TestTokenCount:
    """Tests for token_count."""

    def test_token_count_basic(self) -> None:
        """Basic token count."""
        assert token_count([1, 2, 3, 4, 5]) == 5

    def test_token_count_empty(self) -> None:
        """Empty list => 0."""
        assert token_count([]) == 0

    def test_token_count_single(self) -> None:
        """Single token."""
        assert token_count([42]) == 1

    def test_token_count_large(self) -> None:
        """Large token list."""
        ids = list(range(8192))
        assert token_count(ids) == 8192


# ---------------------------------------------------------------------------
# reverse_token_count tests
# ---------------------------------------------------------------------------


class TestReverseTokenCount:
    """Tests for reverse_token_count."""

    def test_reverse_token_count_basic(self) -> None:
        """Basic reverse token count."""
        assert reverse_token_count([1, 2, 3, 4, 5]) == -5

    def test_reverse_token_count_empty(self) -> None:
        """Empty list => 0."""
        assert reverse_token_count([]) == 0

    def test_reverse_token_count_shorter_is_higher(self) -> None:
        """Shorter responses have higher (less negative) reverse token count."""
        short = reverse_token_count([1, 2])
        long = reverse_token_count([1, 2, 3, 4, 5, 6, 7, 8])
        assert short > long
