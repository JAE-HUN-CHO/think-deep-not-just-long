"""Correlation analysis between thinking metrics and accuracy."""

from __future__ import annotations

import numpy as np
from scipy import stats


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Pearson correlation with p-value.

    Returns:
        Tuple of (correlation coefficient r, p-value).

    Raises:
        ValueError: If arrays have different lengths or fewer than 3 elements.
    """
    if len(x) != len(y):
        raise ValueError(f"Array length mismatch: {len(x)} vs {len(y)}")
    if len(x) < 3:
        raise ValueError(f"Need at least 3 data points, got {len(x)}")

    r, p_value = stats.pearsonr(x, y)
    return float(r), float(p_value)


def binned_accuracy(
    metrics: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 5,
) -> dict[str, object]:
    """Bin samples by metric quantiles, compute accuracy per bin.

    Args:
        metrics: 1D array of metric values (e.g., DTR scores).
        correct: 1D boolean array indicating correctness.
        n_bins: Number of quantile bins.

    Returns:
        Dict with 'bin_edges', 'bin_accuracies', 'bin_counts'.
    """
    if len(metrics) != len(correct):
        raise ValueError(f"Array length mismatch: {len(metrics)} vs {len(correct)}")

    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(metrics, quantiles)

    bin_accuracies: list[float] = []
    bin_counts: list[int] = []

    for i in range(n_bins):
        low = bin_edges[i]
        high = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (metrics >= low) & (metrics <= high)
        else:
            mask = (metrics >= low) & (metrics < high)

        count = int(np.sum(mask))
        bin_counts.append(count)

        if count > 0:
            bin_accuracies.append(float(np.mean(correct[mask])))
        else:
            bin_accuracies.append(0.0)

    return {
        "bin_edges": bin_edges.tolist(),
        "bin_accuracies": bin_accuracies,
        "bin_counts": bin_counts,
    }
