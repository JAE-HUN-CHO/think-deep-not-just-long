"""DTR and prefix-DTR scoring for Think@n candidates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DTRScore:
    """Immutable DTR score for a single candidate."""

    dtr: float
    num_deep_tokens: int
    total_tokens: int
    settling_depths: list[int]


def score_full_dtr(
    layer_distances: np.ndarray,
    num_layers: int,
    gamma: float = 0.5,
    rho: float = 0.85,
) -> DTRScore:
    """Compute full-sequence DTR from per-token, per-layer distances.

    Args:
        layer_distances: shape (num_tokens, num_layers)
        num_layers: total number of layers
        gamma: settling threshold
        rho: deep-thinking ratio threshold
    """
    from think_deep.analysis.dtr import (
        classify_deep_thinking,
        sequence_dtr,
        settling_depth,
    )

    num_tokens = layer_distances.shape[0]
    settling_depths: list[int] = []

    for t in range(num_tokens):
        sd = settling_depth(layer_distances[t], gamma=gamma)
        settling_depths.append(sd)

    depths_array = np.array(settling_depths)
    dtr = sequence_dtr(depths_array, num_layers, rho=rho)
    num_deep = sum(
        1
        for sd in settling_depths
        if classify_deep_thinking(sd, num_layers, rho=rho)
    )

    return DTRScore(
        dtr=dtr,
        num_deep_tokens=num_deep,
        total_tokens=num_tokens,
        settling_depths=settling_depths,
    )


def score_prefix_dtr(
    layer_distances: np.ndarray,
    num_layers: int,
    prefix_len: int = 50,
    gamma: float = 0.5,
    rho: float = 0.85,
) -> DTRScore:
    """Compute prefix-DTR using only the first prefix_len tokens.

    Args:
        layer_distances: shape (num_tokens, num_layers)
        num_layers: total number of layers
        prefix_len: number of tokens to use from the start
        gamma: settling threshold
        rho: deep-thinking ratio threshold
    """
    actual_prefix = min(prefix_len, layer_distances.shape[0])
    prefix_distances = layer_distances[:actual_prefix]
    return score_full_dtr(prefix_distances, num_layers, gamma=gamma, rho=rho)
