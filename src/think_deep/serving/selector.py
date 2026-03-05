"""Backend auto-selection logic based on environment capabilities."""

from __future__ import annotations

import logging

from think_deep.serving.base import ServingBackend
from think_deep.utils.env import get_torch_device, has_mlx, has_vllm, is_apple_silicon

logger = logging.getLogger("think_deep.serving.selector")


def select_backend(
    preference: str = "auto",
    *,
    model_id: str,
    host: str = "127.0.0.1",
    port: int | None = None,
    extra_args: str = "",
) -> ServingBackend:
    """Select the best available serving backend.

    Args:
        preference: Backend name or "auto" for automatic detection.
        model_id: HuggingFace model identifier.
        host: Server bind address (for MLX-LM and vLLM).
        port: Server port (defaults depend on backend).
        extra_args: Extra CLI arguments for server backends.

    Returns:
        An instance of the selected ServingBackend (not yet started).

    Raises:
        ValueError: If the requested backend is unknown.
        RuntimeError: If the requested backend is not available.
    """
    if preference == "auto":
        return _auto_select(model_id=model_id, host=host, port=port, extra_args=extra_args)

    if preference == "transformers":
        return _make_transformers(model_id=model_id)

    if preference == "mlx-lm":
        return _make_mlx(model_id=model_id, host=host, port=port or 8080, extra_args=extra_args)

    if preference == "vllm":
        return _make_vllm(
            model_id=model_id, host=host, port=port or 8000, device="auto", extra_args=extra_args
        )

    if preference == "vllm-cpu":
        return _make_vllm(
            model_id=model_id, host=host, port=port or 8000, device="cpu", extra_args=extra_args
        )

    available = "auto, transformers, mlx-lm, vllm, vllm-cpu"
    raise ValueError(f"Unknown backend '{preference}'. Available: {available}")


def _auto_select(
    *,
    model_id: str,
    host: str,
    port: int | None,
    extra_args: str,
) -> ServingBackend:
    """Automatically select the best backend for the current environment."""
    # Priority 1: Apple Silicon with MLX
    if is_apple_silicon() and has_mlx():
        logger.info("Auto-selected MLX-LM backend (Apple Silicon detected)")
        return _make_mlx(model_id=model_id, host=host, port=port or 8080, extra_args=extra_args)

    device = get_torch_device()

    # Priority 2: CUDA GPU with vLLM
    if device == "cuda" and has_vllm():
        logger.info("Auto-selected vLLM backend (CUDA GPU detected)")
        return _make_vllm(
            model_id=model_id, host=host, port=port or 8000, device="auto", extra_args=extra_args
        )

    # Priority 3: vLLM on CPU
    if has_vllm():
        logger.info("Auto-selected vLLM CPU backend")
        return _make_vllm(
            model_id=model_id, host=host, port=port or 8000, device="cpu", extra_args=extra_args
        )

    # Priority 4: Transformers fallback (always available)
    logger.info("Auto-selected Transformers backend (fallback)")
    return _make_transformers(model_id=model_id)


def _make_transformers(*, model_id: str) -> ServingBackend:
    """Create a TransformersBackend instance."""
    from think_deep.serving.transformers_backend import TransformersBackend

    return TransformersBackend(model_id=model_id)


def _make_mlx(
    *, model_id: str, host: str, port: int, extra_args: str
) -> ServingBackend:
    """Create an MLXBackend instance."""
    from think_deep.serving.mlx_backend import MLXBackend

    return MLXBackend(model_id=model_id, host=host, port=port, extra_args=extra_args)


def _make_vllm(
    *, model_id: str, host: str, port: int, device: str, extra_args: str
) -> ServingBackend:
    """Create a VLLMBackend instance."""
    from think_deep.serving.vllm_backend import VLLMBackend

    return VLLMBackend(model_id=model_id, host=host, port=port, device=device, extra_args=extra_args)
