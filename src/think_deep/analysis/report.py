"""Analysis report generation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TokenReport:
    """Immutable per-token report entry."""

    position: int
    token_id: int
    token_str: str
    settling_depth: int
    is_deep_thinking: bool
    layer_distances: list[float]


@dataclass(frozen=True)
class SequenceReport:
    """Immutable full-sequence analysis report."""

    model_id: str
    input_text: str
    generated_text: str
    num_layers: int
    num_tokens: int
    dtr: float
    num_deep_thinking: int
    gamma: float
    rho: float
    tokens: list[TokenReport]
    baselines: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "model_id": self.model_id,
            "input_text": self.input_text,
            "generated_text": self.generated_text,
            "num_layers": self.num_layers,
            "num_tokens": self.num_tokens,
            "dtr": self.dtr,
            "num_deep_thinking": self.num_deep_thinking,
            "gamma": self.gamma,
            "rho": self.rho,
            "baselines": self.baselines,
            "tokens": [
                {
                    "position": t.position,
                    "token_id": t.token_id,
                    "token_str": t.token_str,
                    "settling_depth": t.settling_depth,
                    "is_deep_thinking": t.is_deep_thinking,
                    "layer_distances": t.layer_distances,
                }
                for t in self.tokens
            ],
        }

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


def save_report(report: SequenceReport, path: str) -> None:
    """Write a SequenceReport to a JSON file."""
    with open(path, "w") as f:
        f.write(report.to_json())
