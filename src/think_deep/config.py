"""Configuration models for Think Deep pipeline."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class ServeBackend(StrEnum):
    AUTO = "auto"
    MLX_LM = "mlx-lm"
    VLLM = "vllm"
    VLLM_CPU = "vllm-cpu"
    TRANSFORMERS = "transformers"


class AnalyzerDevice(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


class DistanceMetric(StrEnum):
    JSD = "jsd"
    KL = "kl"
    COSINE = "cosine"


class ThinkDeepConfig(BaseSettings):
    """Main configuration with env-var support."""

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}

    # Model
    base_model_id: str = Field(default="Qwen/Qwen2.5-7B-Instruct")
    model_revision: str = Field(default="main")
    serve_model_id: str = Field(default="")
    analyze_model_id: str = Field(default="")
    hf_token: str = Field(default="")

    # Serving
    serve_backend: ServeBackend = Field(default=ServeBackend.AUTO)
    vllm_host: str = Field(default="127.0.0.1")
    vllm_port: int = Field(default=8000)
    vllm_dtype: str = Field(default="auto")
    vllm_gpu_memory_utilization: float = Field(default=0.9)
    vllm_extra_args: str = Field(default="")
    mlx_host: str = Field(default="127.0.0.1")
    mlx_port: int = Field(default=8080)
    mlx_extra_args: str = Field(default="")

    # Analysis
    analyzer_backend: str = Field(default="transformers")
    analyzer_device: AnalyzerDevice = Field(default=AnalyzerDevice.AUTO)
    analyzer_dtype: Literal["float16", "bfloat16", "float32"] = Field(default="float16")

    # DTR Parameters
    dtr_gamma: float = Field(default=0.5, ge=0.0, le=1.0)
    dtr_rho: float = Field(default=0.85, ge=0.0, le=1.0)
    dtr_distance: DistanceMetric = Field(default=DistanceMetric.JSD)

    # Think@n
    thinkn_n: int = Field(default=48, ge=1)
    thinkn_top_pct: int = Field(default=50, ge=1, le=100)
    thinkn_prefix_len: int = Field(default=50, ge=1)

    # Sampling
    max_new_tokens: int = Field(default=8192, ge=1)
    temperature: float = Field(default=0.6, ge=0.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    seed: int = Field(default=42)

    # Profile
    run_profile: str = Field(default="portable-research")

    @property
    def effective_serve_model(self) -> str:
        return self.serve_model_id or self.base_model_id

    @property
    def effective_analyze_model(self) -> str:
        return self.analyze_model_id or self.base_model_id
