"""Shared test fixtures for Think Deep tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded random generator for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def uniform_dist() -> np.ndarray:
    """Uniform distribution over 10 categories."""
    return np.full(10, 0.1)


@pytest.fixture
def peaked_dist() -> np.ndarray:
    """Peaked distribution: 90% on first, 10/9% on rest."""
    p = np.full(10, 0.1 / 9)
    p[0] = 0.9
    return p


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR
