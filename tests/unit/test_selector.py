"""Unit tests for serving backend selector."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from think_deep.serving.selector import select_backend


class TestSelectBackendExplicit:
    """Tests for explicit backend selection."""

    def test_backend_selector_explicit_transformers(self) -> None:
        """Explicit 'transformers' returns TransformersBackend."""
        from think_deep.serving.transformers_backend import TransformersBackend

        backend = select_backend("transformers", model_id="sshleifer/tiny-gpt2")
        assert isinstance(backend, TransformersBackend)
        assert backend.name == "transformers"

    @patch("think_deep.serving.selector.has_mlx", return_value=True)
    def test_backend_selector_explicit_mlx(self, _mock_mlx: object) -> None:
        """Explicit 'mlx-lm' returns MLXBackend."""
        from think_deep.serving.mlx_backend import MLXBackend

        backend = select_backend("mlx-lm", model_id="sshleifer/tiny-gpt2")
        assert isinstance(backend, MLXBackend)
        assert backend.name == "mlx-lm"

    @patch("think_deep.serving.selector.has_vllm", return_value=True)
    def test_backend_selector_explicit_vllm(self, _mock_vllm: object) -> None:
        """Explicit 'vllm' returns VLLMBackend."""
        from think_deep.serving.vllm_backend import VLLMBackend

        backend = select_backend("vllm", model_id="sshleifer/tiny-gpt2")
        assert isinstance(backend, VLLMBackend)
        assert backend.name == "vllm"

    def test_backend_selector_unknown_raises(self) -> None:
        """Unknown backend name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown backend"):
            select_backend("nonexistent", model_id="sshleifer/tiny-gpt2")


class TestSelectBackendAuto:
    """Tests for automatic backend selection."""

    @patch("think_deep.serving.selector.is_apple_silicon", return_value=True)
    @patch("think_deep.serving.selector.has_mlx", return_value=True)
    def test_backend_selector_apple_silicon_auto(
        self, _mock_mlx: object, _mock_apple: object
    ) -> None:
        """Apple Silicon + MLX available -> MLXBackend."""
        from think_deep.serving.mlx_backend import MLXBackend

        backend = select_backend("auto", model_id="sshleifer/tiny-gpt2")
        assert isinstance(backend, MLXBackend)

    @patch("think_deep.serving.selector.is_apple_silicon", return_value=False)
    @patch("think_deep.serving.selector.has_mlx", return_value=False)
    @patch("think_deep.serving.selector.get_torch_device", return_value="cuda")
    @patch("think_deep.serving.selector.has_vllm", return_value=True)
    def test_backend_selector_cuda_auto(
        self,
        _mock_vllm: object,
        _mock_device: object,
        _mock_mlx: object,
        _mock_apple: object,
    ) -> None:
        """CUDA + vLLM available -> VLLMBackend."""
        from think_deep.serving.vllm_backend import VLLMBackend

        backend = select_backend("auto", model_id="sshleifer/tiny-gpt2")
        assert isinstance(backend, VLLMBackend)

    @patch("think_deep.serving.selector.is_apple_silicon", return_value=False)
    @patch("think_deep.serving.selector.has_mlx", return_value=False)
    @patch("think_deep.serving.selector.get_torch_device", return_value="cpu")
    @patch("think_deep.serving.selector.has_vllm", return_value=True)
    def test_backend_selector_vllm_cpu_auto(
        self,
        _mock_vllm: object,
        _mock_device: object,
        _mock_mlx: object,
        _mock_apple: object,
    ) -> None:
        """CPU + vLLM available -> VLLMBackend with cpu device."""
        from think_deep.serving.vllm_backend import VLLMBackend

        backend = select_backend("auto", model_id="sshleifer/tiny-gpt2")
        assert isinstance(backend, VLLMBackend)

    @patch("think_deep.serving.selector.is_apple_silicon", return_value=False)
    @patch("think_deep.serving.selector.has_mlx", return_value=False)
    @patch("think_deep.serving.selector.get_torch_device", return_value="cpu")
    @patch("think_deep.serving.selector.has_vllm", return_value=False)
    def test_backend_selector_cpu_only_auto(
        self,
        _mock_vllm: object,
        _mock_device: object,
        _mock_mlx: object,
        _mock_apple: object,
    ) -> None:
        """CPU only, no vLLM -> TransformersBackend fallback."""
        from think_deep.serving.transformers_backend import TransformersBackend

        backend = select_backend("auto", model_id="sshleifer/tiny-gpt2")
        assert isinstance(backend, TransformersBackend)
