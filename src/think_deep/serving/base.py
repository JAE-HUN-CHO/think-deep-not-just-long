"""Abstract base class for all serving backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class GenerationResult:
    """Immutable result from a generation request."""

    text: str
    token_ids: list[int]
    num_tokens: int
    finish_reason: str
    metadata: dict[str, object] = field(default_factory=dict)


class ServingBackend(ABC):
    """Abstract interface for model serving backends.

    All backends (transformers, MLX-LM, vLLM) implement this interface
    to provide a uniform generation API.
    """

    @abstractmethod
    def start(self) -> None:
        """Start the serving backend (e.g., load model or launch server process)."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 0,
        seed: int | None = None,
    ) -> GenerationResult:
        """Generate completion for a prompt."""

    @abstractmethod
    def health(self) -> bool:
        """Check if backend is healthy and ready."""

    @abstractmethod
    def shutdown(self) -> None:
        """Gracefully shut down the backend."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend identifier string."""
