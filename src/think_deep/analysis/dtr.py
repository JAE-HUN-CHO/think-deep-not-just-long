"""DTR (Deep-Thinking Ratio) core math module.

Pure numpy functions for Jensen-Shannon divergence, settling depth,
deep-thinking classification, and sequence DTR calculation.

All functions are pure — no side effects, no mutation.
Uses natural log (base e) throughout. JSD range: [0, ln(2)].
"""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-12


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon divergence between two distributions.

    Args:
        p: Probability distribution (sums to 1).
        q: Probability distribution (sums to 1, same shape as p).

    Returns:
        JSD(p, q) in [0, ln(2)], using natural log.
    """
    # Clamp to avoid log(0)
    p_safe = np.clip(p, _EPS, None)
    q_safe = np.clip(q, _EPS, None)

    # Re-normalize after clipping to maintain valid distributions
    p_safe = p_safe / p_safe.sum()
    q_safe = q_safe / q_safe.sum()

    m = 0.5 * (p_safe + q_safe)

    kl_pm = np.sum(p_safe * np.log(p_safe / m))
    kl_qm = np.sum(q_safe * np.log(q_safe / m))

    result = 0.5 * kl_pm + 0.5 * kl_qm

    # Clamp to valid range [0, ln(2)] to handle floating-point noise
    return float(np.clip(result, 0.0, math.log(2)))


def settling_depth(layer_distances: np.ndarray, gamma: float = 0.5) -> int:
    """Find the settling depth from per-layer JSD distances.

    Walks from the last layer backward toward the first, tracking a running
    minimum of distances. The settling depth is the **deepest** layer
    (largest 1-indexed number) where the running minimum first drops below
    *gamma* during this backward walk.

    Physical meaning: a large settling depth means the token only stabilised
    in the later layers (deep processing required). A small settling depth
    means even shallow layers agreed with the final output.

    Since the running minimum is monotonically non-increasing, once it drops
    below gamma it stays below. The "first drop" during the backward walk
    is therefore the deepest qualifying layer.

    If the running min never drops below gamma, returns L (the total
    number of layers, meaning the token never truly settled).

    Args:
        layer_distances: Array of shape (L,) where layer_distances[i] is the
            JSD between layer i+1 and the final layer. 0-indexed internally,
            but the returned depth is 1-indexed.
        gamma: Threshold for settling. Default 0.5.

    Returns:
        Settling depth as a 1-indexed layer number in [1, L].
    """
    n = len(layer_distances)
    if n == 0:
        return 0

    # Walk backward from end, tracking running min.
    # Return the FIRST (deepest) layer where cummin drops below gamma.
    cummin = float("inf")

    for i in range(n - 1, -1, -1):
        cummin = min(cummin, float(layer_distances[i]))
        if cummin < gamma:
            return i + 1  # 1-indexed, first crossing during backward walk

    # Running min never dropped below gamma
    return n


def classify_deep_thinking(settling: int, num_layers: int, rho: float = 0.85) -> bool:
    """Classify whether a token is deep-thinking.

    A token is deep-thinking if its settling depth >= ceil(rho * num_layers).

    Args:
        settling: The settling depth (1-indexed layer number).
        num_layers: Total number of layers L.
        rho: Threshold ratio. Default 0.85.

    Returns:
        True if the token is deep-thinking.
    """
    threshold = math.ceil(rho * num_layers)
    return settling >= threshold


def sequence_dtr(
    settling_depths: np.ndarray, num_layers: int, rho: float = 0.85
) -> float:
    """Compute the Deep-Thinking Ratio for a sequence.

    DTR = count(deep_thinking_tokens) / total_generated_tokens

    Args:
        settling_depths: Array of settling depths (1-indexed) for each token.
        num_layers: Total number of layers L.
        rho: Threshold ratio for deep-thinking classification.

    Returns:
        DTR in [0, 1]. Returns 0.0 for empty input.
    """
    if len(settling_depths) == 0:
        return 0.0

    threshold = math.ceil(rho * num_layers)
    deep_count = int(np.sum(settling_depths >= threshold))
    return float(deep_count / len(settling_depths))
