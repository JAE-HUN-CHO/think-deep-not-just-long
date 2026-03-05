"""Environment detection and capability reporting."""

from __future__ import annotations

import importlib.util
import platform
import sys


def has_package(name: str) -> bool:
    """Check if a Python package is importable."""
    return importlib.util.find_spec(name) is not None


def get_torch_device() -> str:
    """Detect best available torch device."""
    if not has_package("torch"):
        return "none"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def has_mlx() -> bool:
    """Check if MLX is available (Apple Silicon only)."""
    return has_package("mlx") and has_package("mlx_lm")


def has_vllm() -> bool:
    """Check if vLLM is importable."""
    return has_package("vllm")


def is_apple_silicon() -> bool:
    """Check if running on Apple Silicon."""
    return platform.machine() == "arm64" and platform.system() == "Darwin"


def get_environment_info() -> dict[str, str]:
    """Collect environment diagnostics."""
    info: dict[str, str] = {
        "platform": f"{platform.system()} {platform.machine()}",
        "python": sys.version.split()[0],
        "apple_silicon": str(is_apple_silicon()),
        "torch_device": get_torch_device(),
        "mlx_available": str(has_mlx()),
        "vllm_available": str(has_vllm()),
    }

    if has_package("torch"):
        import torch
        info["torch_version"] = torch.__version__

    if has_package("transformers"):
        import transformers
        info["transformers_version"] = transformers.__version__

    if has_package("mlx"):
        try:
            import mlx.core as mx
            info["mlx_version"] = mx.__version__
        except (ImportError, AttributeError):
            info["mlx_version"] = "installed (version unknown)"

    return info
