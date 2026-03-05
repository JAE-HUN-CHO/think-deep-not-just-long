"""Execution profiles for different environments and use cases."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    """Immutable execution profile."""

    name: str
    model_id: str
    n: int
    max_new_tokens: int
    eta_pct: int
    temperature: float = 0.6
    top_p: float = 0.95
    description: str = ""


PROFILES: dict[str, Profile] = {
    "smoke-cpu": Profile(
        name="smoke-cpu",
        model_id="sshleifer/tiny-gpt2",
        n=2,
        max_new_tokens=32,
        eta_pct=50,
        description="CI and unit testing on CPU",
    ),
    "smoke-mlx": Profile(
        name="smoke-mlx",
        model_id="sshleifer/tiny-gpt2",
        n=2,
        max_new_tokens=32,
        eta_pct=50,
        description="Apple Silicon functional validation",
    ),
    "portable-research": Profile(
        name="portable-research",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        n=8,
        max_new_tokens=512,
        eta_pct=50,
        description="Local research and validation",
    ),
    "paper-research": Profile(
        name="paper-research",
        model_id="",
        n=48,
        max_new_tokens=8192,
        eta_pct=50,
        description="Paper reproduction (GPU recommended)",
    ),
}


def get_profile(name: str) -> Profile:
    """Get a profile by name, raising ValueError if not found."""
    if name not in PROFILES:
        available = ", ".join(sorted(PROFILES.keys()))
        raise ValueError(f"Unknown profile '{name}'. Available: {available}")
    return PROFILES[name]
