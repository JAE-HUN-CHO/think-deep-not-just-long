"""Integration tests for serving backends (TransformersBackend)."""

from __future__ import annotations

import pytest

from think_deep.serving.base import GenerationResult
from think_deep.serving.transformers_backend import TransformersBackend

TINY_MODEL = "sshleifer/tiny-gpt2"


@pytest.fixture
def transformers_backend() -> TransformersBackend:
    """Create a TransformersBackend with a tiny model for testing."""
    return TransformersBackend(model_id=TINY_MODEL)


class TestTransformersBackendLifecycle:
    """Test the full lifecycle of TransformersBackend."""

    def test_transformers_backend_lifecycle(
        self, transformers_backend: TransformersBackend
    ) -> None:
        """Start -> health -> generate -> shutdown lifecycle works."""
        backend = transformers_backend

        # Before start, health should be False
        assert backend.health() is False

        # Start loads the model
        backend.start()
        assert backend.health() is True

        # Generate produces a result
        result = backend.generate("Hello world", max_tokens=16)
        assert isinstance(result, GenerationResult)
        assert len(result.text) > 0

        # Shutdown cleans up
        backend.shutdown()
        assert backend.health() is False

    def test_transformers_backend_generates_text(
        self, transformers_backend: TransformersBackend
    ) -> None:
        """Output contains text and token_ids."""
        backend = transformers_backend
        backend.start()

        try:
            result = backend.generate("The quick brown fox", max_tokens=20)
            assert isinstance(result.text, str)
            assert len(result.text) > 0
            assert isinstance(result.token_ids, list)
            assert len(result.token_ids) > 0
            assert all(isinstance(t, int) for t in result.token_ids)
            assert result.num_tokens == len(result.token_ids)
            assert result.finish_reason in ("length", "stop")
            assert isinstance(result.metadata, dict)
        finally:
            backend.shutdown()

    def test_transformers_backend_respects_max_tokens(
        self, transformers_backend: TransformersBackend
    ) -> None:
        """Generation respects the max_tokens limit."""
        backend = transformers_backend
        backend.start()

        try:
            result_short = backend.generate("Hello", max_tokens=5)
            result_long = backend.generate("Hello", max_tokens=30)
            assert result_short.num_tokens <= 5
            assert result_long.num_tokens <= 30
            # The longer generation should produce at least as many tokens
            assert result_long.num_tokens >= result_short.num_tokens
        finally:
            backend.shutdown()
