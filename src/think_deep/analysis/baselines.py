"""Baseline metrics for LLM output quality assessment.

Pure numpy functions for average log probability, negative perplexity,
negative entropy, and self-certainty.

All functions are pure -- no side effects, no mutation.
Uses natural log (base e) throughout.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def avg_log_prob(log_probs: np.ndarray) -> float:
    """Compute the mean of log probabilities.

    Args:
        log_probs: Array of log probabilities for generated tokens.

    Returns:
        Mean log probability. Returns 0.0 for empty input.
    """
    if len(log_probs) == 0:
        return 0.0
    return float(np.mean(log_probs))


def neg_perplexity(log_probs: np.ndarray) -> float:
    """Compute negative perplexity: -exp(-avg_log_prob).

    Negative so that higher (less negative) values indicate better
    predictions, making it comparable to other "higher is better" metrics.

    Args:
        log_probs: Array of log probabilities for generated tokens.

    Returns:
        Negative perplexity. Returns 0.0 for empty input.
    """
    if len(log_probs) == 0:
        return 0.0
    mean_lp = float(np.mean(log_probs))
    return -float(np.exp(-mean_lp))


def neg_entropy(token_distributions: np.ndarray) -> float:
    """Compute negative mean Shannon entropy over token distributions.

    H(p) = -sum(p * ln(p))
    neg_entropy = -mean(H(p_t))

    Args:
        token_distributions: Array of shape (T, V) where each row is a
            probability distribution over vocabulary V for token t.

    Returns:
        Negative mean entropy. Returns 0.0 for empty input.
    """
    if token_distributions.shape[0] == 0:
        return 0.0

    # Clamp to avoid log(0)
    p = np.clip(token_distributions, _EPS, None)

    # Shannon entropy per token: H(p_t) = -sum(p * ln(p))
    entropies = -np.sum(p * np.log(p), axis=1)

    return -float(np.mean(entropies))


def self_certainty(token_distributions: np.ndarray) -> float:
    """Compute mean KL(uniform || p_t) over token distributions.

    Measures how far each output distribution is from uniform.
    KL(uniform || p) = sum(uniform * ln(uniform / p))

    Args:
        token_distributions: Array of shape (T, V) where each row is a
            probability distribution over vocabulary V for token t.

    Returns:
        Mean KL divergence from uniform. Returns 0.0 for empty input.
    """
    if token_distributions.shape[0] == 0:
        return 0.0

    v = token_distributions.shape[1]
    uniform = 1.0 / v

    # Clamp to avoid log(0) and division by zero
    p = np.clip(token_distributions, _EPS, None)

    # KL(uniform || p_t) = sum(uniform * ln(uniform / p_t))
    # = sum((1/V) * ln((1/V) / p_t))
    kl_per_token = np.sum(uniform * np.log(uniform / p), axis=1)

    return float(np.mean(kl_per_token))


def token_count(token_ids: list[int]) -> int:
    """Token count baseline: simply the number of generated tokens.

    Higher values indicate longer thinking chains.

    Args:
        token_ids: List of generated token IDs.

    Returns:
        Number of tokens (length of the list).
    """
    return len(token_ids)


def reverse_token_count(token_ids: list[int]) -> int:
    """Reverse token count baseline: negative number of generated tokens.

    Higher (less negative) values indicate shorter thinking chains.
    Tests the hypothesis that shorter responses are better.

    Args:
        token_ids: List of generated token IDs.

    Returns:
        Negative number of tokens.
    """
    return -len(token_ids)
