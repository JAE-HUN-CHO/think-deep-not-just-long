"""Tests for DTR (Deep-Thinking Ratio) core math module.

TDD: These tests are written FIRST, before implementation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from think_deep.analysis.dtr import (
    classify_deep_thinking,
    jsd,
    sequence_dtr,
    settling_depth,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LN2 = math.log(2)


def _make_distribution(size: int, rng: np.random.Generator) -> np.ndarray:
    """Create a valid probability distribution of given size."""
    raw = rng.random(size)
    return raw / raw.sum()


# hypothesis strategy: valid probability distributions
def _prob_dist(size: int = 10):
    """Hypothesis strategy for a probability distribution of *size* elements."""
    return (
        arrays(
            dtype=np.float64,
            shape=(size,),
            elements=st.floats(min_value=1e-8, max_value=1.0),
        )
        .map(lambda a: a / a.sum())
    )


# ---------------------------------------------------------------------------
# JSD tests
# ---------------------------------------------------------------------------


class TestJSD:
    """Tests for Jensen-Shannon Divergence."""

    def test_jsd_identical_distributions_returns_zero(self) -> None:
        """JSD(p, p) must be exactly 0."""
        p = np.array([0.1, 0.2, 0.3, 0.4])
        result = jsd(p, p)
        assert result == pytest.approx(0.0, abs=1e-12)

    def test_jsd_symmetry(self) -> None:
        """JSD(p, q) must equal JSD(q, p)."""
        p = np.array([0.1, 0.2, 0.3, 0.4])
        q = np.array([0.4, 0.3, 0.2, 0.1])
        assert jsd(p, q) == pytest.approx(jsd(q, p), abs=1e-12)

    def test_jsd_range_zero_to_ln2(self) -> None:
        """JSD must be in [0, ln(2)]."""
        p = np.array([0.9, 0.05, 0.05])
        q = np.array([0.05, 0.05, 0.9])
        result = jsd(p, q)
        assert 0.0 <= result <= LN2 + 1e-12

    def test_jsd_known_distributions(self) -> None:
        """Verify JSD against hand-calculated value.

        p = [0.5, 0.5], q = [~1, ~0]
        Compute expected via direct KL formula to verify implementation.
        """
        p = np.array([0.5, 0.5])
        q = np.array([1.0 - 1e-12, 1e-12])
        result = jsd(p, q)
        # Compute expected manually using same epsilon-safe approach
        eps = 1e-12
        p_safe = np.clip(p, eps, None)
        q_safe = np.clip(q, eps, None)
        p_safe = p_safe / p_safe.sum()
        q_safe = q_safe / q_safe.sum()
        m = 0.5 * (p_safe + q_safe)
        kl_pm = np.sum(p_safe * np.log(p_safe / m))
        kl_qm = np.sum(q_safe * np.log(q_safe / m))
        expected = float(np.clip(0.5 * kl_pm + 0.5 * kl_qm, 0.0, LN2))
        assert result == pytest.approx(expected, abs=1e-8)

    def test_jsd_handles_zeros_in_distribution(self) -> None:
        """JSD must not produce NaN or inf when distributions contain zeros."""
        p = np.array([0.0, 0.5, 0.5])
        q = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
        result = jsd(p, q)
        assert np.isfinite(result)
        assert 0.0 <= result <= LN2 + 1e-12

    def test_jsd_disjoint_distributions_max(self) -> None:
        """Disjoint distributions should yield JSD close to ln(2)."""
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        result = jsd(p, q)
        assert result == pytest.approx(LN2, abs=1e-6)

    @given(p=_prob_dist(10), q=_prob_dist(10))
    @settings(max_examples=200)
    def test_jsd_symmetry_property(self, p: np.ndarray, q: np.ndarray) -> None:
        """Property: JSD(p, q) == JSD(q, p) for any distributions."""
        assert jsd(p, q) == pytest.approx(jsd(q, p), abs=1e-10)

    @given(p=_prob_dist(10), q=_prob_dist(10))
    @settings(max_examples=200)
    def test_jsd_range_property(self, p: np.ndarray, q: np.ndarray) -> None:
        """Property: 0 <= JSD(p, q) <= ln(2)."""
        result = jsd(p, q)
        assert -1e-12 <= result <= LN2 + 1e-12

    @given(p=_prob_dist(10))
    @settings(max_examples=100)
    def test_jsd_self_zero_property(self, p: np.ndarray) -> None:
        """Property: JSD(p, p) == 0."""
        assert jsd(p, p) == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Settling depth tests
# ---------------------------------------------------------------------------


class TestSettlingDepth:
    """Tests for settling depth calculation.

    The settling depth uses the following algorithm:
      - Walk from layer L (last) backward to layer 1.
      - Track a running minimum of distances.
      - The settling depth is the DEEPEST layer (largest 1-indexed number)
        where the running min first drops below gamma.
      - If running min never drops below gamma, settling_depth = L
        (the token needed all layers and never truly settled).

    Physical meaning: a LARGE settling depth means the token's representation
    only stabilized late (deep processing needed). A SMALL settling depth
    means even shallow layers agreed with the final output.
    """

    def test_settling_depth_all_below_gamma(self) -> None:
        """All layers below gamma => first crossing at layer L (last layer).

        When every layer has distance < gamma, the running min is already
        below gamma at the very first step of the backward walk (layer L).
        """
        distances = np.full(10, 0.01)
        result = settling_depth(distances, gamma=0.5)
        assert result == 10

    def test_settling_depth_never_settles(self) -> None:
        """All layers above gamma => depth = L (never settles)."""
        distances = np.full(10, 0.6)
        result = settling_depth(distances, gamma=0.5)
        assert result == 10

    def test_settling_depth_cumulative_min(self) -> None:
        """Verify the running minimum logic from last layer backward.

        distances = [0.8, 0.7, 0.6, 0.55, 0.52, 0.51, 0.48, 0.6, 0.55, 0.52]
                      L1   L2   L3   L4    L5    L6    L7    L8   L9    L10

        Walk from L10 backward, tracking running min (cummin):
          L10 (idx 9): d=0.52, cummin=0.52  >= 0.5 -> not below
          L9  (idx 8): d=0.55, cummin=0.52  >= 0.5 -> not below
          L8  (idx 7): d=0.6,  cummin=0.52  >= 0.5 -> not below
          L7  (idx 6): d=0.48, cummin=0.48  < 0.5  -> FIRST crossing! depth=7
        """
        distances = np.array([0.8, 0.7, 0.6, 0.55, 0.52, 0.51, 0.48, 0.6, 0.55, 0.52])
        result = settling_depth(distances, gamma=0.5)
        assert result == 7

    def test_settling_depth_last_layer_settles(self) -> None:
        """If the last layer itself is below gamma, depth = L."""
        distances = np.array([0.8, 0.7, 0.6, 0.55, 0.52, 0.51, 0.58, 0.6, 0.55, 0.3])
        # Walk from end:
        #   L10 (idx 9): d=0.3, cummin=0.3 < 0.5 -> FIRST crossing at L10
        result = settling_depth(distances, gamma=0.5)
        assert result == 10

    def test_settling_depth_first_layer_triggers(self) -> None:
        """If running min only drops below gamma at layer 1, depth = 1."""
        distances = np.array([0.1, 0.7, 0.6, 0.55, 0.52, 0.51, 0.58, 0.6, 0.55, 0.52])
        # Walk from end:
        #   L10: 0.52, cummin=0.52 >= 0.5
        #   L9:  0.55, cummin=0.52 >= 0.5
        #   ...  cummin stays at 0.51 (from L6) which is >= 0.5
        #   L1:  0.1,  cummin=0.1  < 0.5 -> FIRST crossing at L1
        result = settling_depth(distances, gamma=0.5)
        assert result == 1

    def test_settling_depth_single_layer(self) -> None:
        """Single layer array."""
        # Below gamma -> first crossing at L=1
        assert settling_depth(np.array([0.1]), gamma=0.5) == 1
        # Above gamma -> never settles -> depth = L = 1
        assert settling_depth(np.array([0.8]), gamma=0.5) == 1

    def test_settling_depth_monotonically_decreasing(self) -> None:
        """Typical case: distances decrease toward the final layer.

        distances = [0.9, 0.7, 0.5, 0.3, 0.1]  (L=5, gamma=0.5)
        Walk backward:
          L5 (idx 4): d=0.1, cummin=0.1 < 0.5 -> FIRST crossing at L5
        """
        distances = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
        result = settling_depth(distances, gamma=0.5)
        assert result == 5

    def test_settling_depth_middle_spike(self) -> None:
        """A spike in the middle should not affect settling if later layers are stable.

        distances = [0.1, 0.1, 0.8, 0.1, 0.1]  (L=5, gamma=0.5)
        Walk backward:
          L5 (idx 4): d=0.1, cummin=0.1 < 0.5 -> FIRST crossing at L5
        """
        distances = np.array([0.1, 0.1, 0.8, 0.1, 0.1])
        result = settling_depth(distances, gamma=0.5)
        assert result == 5


# ---------------------------------------------------------------------------
# Deep-thinking classification tests
# ---------------------------------------------------------------------------


class TestClassifyDeepThinking:
    """Tests for classify_deep_thinking."""

    def test_classify_deep_thinking_late_regime(self) -> None:
        """settling >= ceil(rho * L) => deep-thinking."""
        # L = 32, rho = 0.85 => ceil(0.85 * 32) = ceil(27.2) = 28
        assert classify_deep_thinking(settling=28, num_layers=32, rho=0.85) is True
        assert classify_deep_thinking(settling=32, num_layers=32, rho=0.85) is True

    def test_classify_deep_thinking_early_regime(self) -> None:
        """settling < ceil(rho * L) => not deep-thinking."""
        # ceil(0.85 * 32) = 28
        assert classify_deep_thinking(settling=27, num_layers=32, rho=0.85) is False
        assert classify_deep_thinking(settling=1, num_layers=32, rho=0.85) is False

    def test_classify_deep_thinking_boundary(self) -> None:
        """Exact boundary: settling == ceil(rho * L)."""
        # L=10, rho=0.5 => ceil(5.0) = 5
        assert classify_deep_thinking(settling=5, num_layers=10, rho=0.5) is True
        assert classify_deep_thinking(settling=4, num_layers=10, rho=0.5) is False

    def test_classify_deep_thinking_rho_one(self) -> None:
        """rho=1.0 => only settling at the last layer counts."""
        assert classify_deep_thinking(settling=10, num_layers=10, rho=1.0) is True
        assert classify_deep_thinking(settling=9, num_layers=10, rho=1.0) is False


# ---------------------------------------------------------------------------
# Sequence DTR tests
# ---------------------------------------------------------------------------


class TestSequenceDTR:
    """Tests for sequence_dtr."""

    def test_sequence_dtr_all_deep(self) -> None:
        """All tokens are deep-thinking => DTR = 1.0."""
        # L=10, rho=0.85 => threshold = ceil(8.5) = 9
        depths = np.array([9, 10, 9, 10, 10])
        result = sequence_dtr(depths, num_layers=10, rho=0.85)
        assert result == pytest.approx(1.0)

    def test_sequence_dtr_none_deep(self) -> None:
        """No tokens are deep-thinking => DTR = 0.0."""
        depths = np.array([1, 2, 3, 4, 5])
        result = sequence_dtr(depths, num_layers=10, rho=0.85)
        assert result == pytest.approx(0.0)

    def test_sequence_dtr_mixed(self) -> None:
        """Mix of deep and shallow => correct ratio."""
        # L=10, rho=0.85 => threshold = ceil(8.5) = 9
        # Deep tokens: settling >= 9
        depths = np.array([1, 2, 9, 10, 5])  # 2 out of 5 are deep
        result = sequence_dtr(depths, num_layers=10, rho=0.85)
        assert result == pytest.approx(2.0 / 5.0)

    def test_sequence_dtr_empty(self) -> None:
        """Empty array => DTR = 0.0."""
        depths = np.array([], dtype=np.int64)
        result = sequence_dtr(depths, num_layers=10, rho=0.85)
        assert result == pytest.approx(0.0)

    @given(
        depths=arrays(
            dtype=np.int64,
            shape=st.integers(min_value=1, max_value=50),
            elements=st.integers(min_value=1, max_value=32),
        )
    )
    @settings(max_examples=200)
    def test_sequence_dtr_range_property(self, depths: np.ndarray) -> None:
        """Property: 0 <= DTR <= 1."""
        result = sequence_dtr(depths, num_layers=32, rho=0.85)
        assert 0.0 <= result <= 1.0
