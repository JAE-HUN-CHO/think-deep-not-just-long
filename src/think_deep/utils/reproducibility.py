"""Reproducibility utilities: seeding and metadata capture."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class RunMetadata:
    """Immutable snapshot of run parameters for reproducibility."""

    model_id: str
    model_revision: str
    backend: str
    seed: int
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "backend": self.backend,
            "seed": self.seed,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "timestamp": self.timestamp,
            **self.extra,
        }


def set_all_seeds(seed: int) -> None:
    """Set random seeds for reproducibility across frameworks."""
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
