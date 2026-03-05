"""Unit tests for think_deep.config module."""

from __future__ import annotations

import pytest

from think_deep.config import (
    AnalyzerDevice,
    DistanceMetric,
    ServeBackend,
    ThinkDeepConfig,
)


# ---------------------------------------------------------------------------
# StrEnum: ServeBackend
# ---------------------------------------------------------------------------


class TestServeBackend:
    """Tests for ServeBackend StrEnum."""

    def test_all_values_are_strings(self) -> None:
        for member in ServeBackend:
            assert isinstance(member, str)

    def test_member_string_equality(self) -> None:
        assert ServeBackend.AUTO == "auto"
        assert ServeBackend.MLX_LM == "mlx-lm"
        assert ServeBackend.VLLM == "vllm"
        assert ServeBackend.VLLM_CPU == "vllm-cpu"
        assert ServeBackend.TRANSFORMERS == "transformers"

    def test_member_count(self) -> None:
        assert len(ServeBackend) == 5

    def test_construct_from_string(self) -> None:
        assert ServeBackend("auto") is ServeBackend.AUTO
        assert ServeBackend("mlx-lm") is ServeBackend.MLX_LM
        assert ServeBackend("vllm") is ServeBackend.VLLM
        assert ServeBackend("vllm-cpu") is ServeBackend.VLLM_CPU
        assert ServeBackend("transformers") is ServeBackend.TRANSFORMERS

    def test_invalid_value_raises(self) -> None:
        with pytest.raises(ValueError):
            ServeBackend("nonexistent")


# ---------------------------------------------------------------------------
# StrEnum: AnalyzerDevice
# ---------------------------------------------------------------------------


class TestAnalyzerDevice:
    """Tests for AnalyzerDevice StrEnum."""

    def test_all_values_are_strings(self) -> None:
        for member in AnalyzerDevice:
            assert isinstance(member, str)

    def test_member_string_equality(self) -> None:
        assert AnalyzerDevice.AUTO == "auto"
        assert AnalyzerDevice.CPU == "cpu"
        assert AnalyzerDevice.MPS == "mps"
        assert AnalyzerDevice.CUDA == "cuda"

    def test_member_count(self) -> None:
        assert len(AnalyzerDevice) == 4

    def test_construct_from_string(self) -> None:
        assert AnalyzerDevice("auto") is AnalyzerDevice.AUTO
        assert AnalyzerDevice("cpu") is AnalyzerDevice.CPU
        assert AnalyzerDevice("mps") is AnalyzerDevice.MPS
        assert AnalyzerDevice("cuda") is AnalyzerDevice.CUDA

    def test_invalid_value_raises(self) -> None:
        with pytest.raises(ValueError):
            AnalyzerDevice("tpu")


# ---------------------------------------------------------------------------
# StrEnum: DistanceMetric
# ---------------------------------------------------------------------------


class TestDistanceMetric:
    """Tests for DistanceMetric StrEnum."""

    def test_all_values_are_strings(self) -> None:
        for member in DistanceMetric:
            assert isinstance(member, str)

    def test_member_string_equality(self) -> None:
        assert DistanceMetric.JSD == "jsd"
        assert DistanceMetric.KL == "kl"
        assert DistanceMetric.COSINE == "cosine"

    def test_member_count(self) -> None:
        assert len(DistanceMetric) == 3

    def test_construct_from_string(self) -> None:
        assert DistanceMetric("jsd") is DistanceMetric.JSD
        assert DistanceMetric("kl") is DistanceMetric.KL
        assert DistanceMetric("cosine") is DistanceMetric.COSINE

    def test_invalid_value_raises(self) -> None:
        with pytest.raises(ValueError):
            DistanceMetric("euclidean")


# ---------------------------------------------------------------------------
# ThinkDeepConfig: defaults
# ---------------------------------------------------------------------------


class TestThinkDeepConfigDefaults:
    """Tests for ThinkDeepConfig default field values."""

    def setup_method(self) -> None:
        # Isolate from any .env file or real environment variables by
        # overriding _env_file to a non-existent path.
        self.cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]

    def test_base_model_id_default(self) -> None:
        assert self.cfg.base_model_id == "Qwen/Qwen2.5-7B-Instruct"

    def test_model_revision_default(self) -> None:
        assert self.cfg.model_revision == "main"

    def test_serve_model_id_default_empty(self) -> None:
        assert self.cfg.serve_model_id == ""

    def test_analyze_model_id_default_empty(self) -> None:
        assert self.cfg.analyze_model_id == ""

    def test_hf_token_default_empty(self) -> None:
        assert self.cfg.hf_token == ""

    def test_serve_backend_default(self) -> None:
        assert self.cfg.serve_backend == ServeBackend.AUTO

    def test_vllm_host_default(self) -> None:
        assert self.cfg.vllm_host == "127.0.0.1"

    def test_vllm_port_default(self) -> None:
        assert self.cfg.vllm_port == 8000

    def test_vllm_dtype_default(self) -> None:
        assert self.cfg.vllm_dtype == "auto"

    def test_vllm_gpu_memory_utilization_default(self) -> None:
        assert self.cfg.vllm_gpu_memory_utilization == pytest.approx(0.9)

    def test_mlx_host_default(self) -> None:
        assert self.cfg.mlx_host == "127.0.0.1"

    def test_mlx_port_default(self) -> None:
        assert self.cfg.mlx_port == 8080

    def test_analyzer_backend_default(self) -> None:
        assert self.cfg.analyzer_backend == "transformers"

    def test_analyzer_device_default(self) -> None:
        assert self.cfg.analyzer_device == AnalyzerDevice.AUTO

    def test_analyzer_dtype_default(self) -> None:
        assert self.cfg.analyzer_dtype == "float16"

    def test_dtr_gamma_default(self) -> None:
        assert self.cfg.dtr_gamma == pytest.approx(0.5)

    def test_dtr_rho_default(self) -> None:
        assert self.cfg.dtr_rho == pytest.approx(0.85)

    def test_dtr_distance_default(self) -> None:
        assert self.cfg.dtr_distance == DistanceMetric.JSD

    def test_thinkn_n_default(self) -> None:
        assert self.cfg.thinkn_n == 48

    def test_thinkn_top_pct_default(self) -> None:
        assert self.cfg.thinkn_top_pct == 50

    def test_thinkn_prefix_len_default(self) -> None:
        assert self.cfg.thinkn_prefix_len == 50

    def test_max_new_tokens_default(self) -> None:
        assert self.cfg.max_new_tokens == 8192

    def test_temperature_default(self) -> None:
        assert self.cfg.temperature == pytest.approx(0.6)

    def test_top_p_default(self) -> None:
        assert self.cfg.top_p == pytest.approx(0.95)

    def test_top_k_default(self) -> None:
        assert self.cfg.top_k == 0

    def test_seed_default(self) -> None:
        assert self.cfg.seed == 42

    def test_run_profile_default(self) -> None:
        assert self.cfg.run_profile == "portable-research"


# ---------------------------------------------------------------------------
# ThinkDeepConfig: env-var overrides
# ---------------------------------------------------------------------------


class TestThinkDeepConfigEnvOverride:
    """Tests that environment variables correctly override defaults."""

    def test_override_base_model_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BASE_MODEL_ID", "meta-llama/Llama-3-8B")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.base_model_id == "meta-llama/Llama-3-8B"

    def test_override_serve_backend_mlx(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SERVE_BACKEND", "mlx-lm")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.serve_backend == ServeBackend.MLX_LM

    def test_override_serve_backend_vllm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SERVE_BACKEND", "vllm")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.serve_backend == ServeBackend.VLLM

    def test_override_vllm_port(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("VLLM_PORT", "9000")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.vllm_port == 9000

    def test_override_seed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SEED", "123")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.seed == 123

    def test_override_temperature(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEMPERATURE", "0.8")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.temperature == pytest.approx(0.8)

    def test_override_analyzer_device_cuda(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANALYZER_DEVICE", "cuda")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.analyzer_device == AnalyzerDevice.CUDA

    def test_override_dtr_distance_cosine(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DTR_DISTANCE", "cosine")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.dtr_distance == DistanceMetric.COSINE

    def test_override_analyzer_dtype_bfloat16(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANALYZER_DTYPE", "bfloat16")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.analyzer_dtype == "bfloat16"

    def test_extra_env_var_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """extra='ignore' means unknown env vars don't raise."""
        monkeypatch.setenv("TOTALLY_UNKNOWN_FIELD", "boom")
        cfg = ThinkDeepConfig(_env_file=None)  # type: ignore[call-arg]
        assert not hasattr(cfg, "totally_unknown_field")


# ---------------------------------------------------------------------------
# ThinkDeepConfig: field validation
# ---------------------------------------------------------------------------


class TestThinkDeepConfigValidation:
    """Tests for Pydantic field constraints."""

    def test_dtr_gamma_below_zero_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(dtr_gamma=-0.01, _env_file=None)  # type: ignore[call-arg]

    def test_dtr_gamma_above_one_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(dtr_gamma=1.01, _env_file=None)  # type: ignore[call-arg]

    def test_dtr_rho_below_zero_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(dtr_rho=-0.01, _env_file=None)  # type: ignore[call-arg]

    def test_dtr_rho_above_one_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(dtr_rho=1.01, _env_file=None)  # type: ignore[call-arg]

    def test_thinkn_n_zero_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(thinkn_n=0, _env_file=None)  # type: ignore[call-arg]

    def test_thinkn_top_pct_zero_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(thinkn_top_pct=0, _env_file=None)  # type: ignore[call-arg]

    def test_thinkn_top_pct_above_100_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(thinkn_top_pct=101, _env_file=None)  # type: ignore[call-arg]

    def test_thinkn_prefix_len_zero_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(thinkn_prefix_len=0, _env_file=None)  # type: ignore[call-arg]

    def test_max_new_tokens_zero_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(max_new_tokens=0, _env_file=None)  # type: ignore[call-arg]

    def test_temperature_negative_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(temperature=-0.01, _env_file=None)  # type: ignore[call-arg]

    def test_top_p_above_one_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(top_p=1.01, _env_file=None)  # type: ignore[call-arg]

    def test_top_k_negative_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(top_k=-1, _env_file=None)  # type: ignore[call-arg]

    def test_analyzer_dtype_invalid_raises(self) -> None:
        with pytest.raises(Exception):
            ThinkDeepConfig(analyzer_dtype="int8", _env_file=None)  # type: ignore[call-arg]

    def test_valid_boundary_values_accepted(self) -> None:
        cfg = ThinkDeepConfig(
            dtr_gamma=0.0,
            dtr_rho=1.0,
            thinkn_n=1,
            thinkn_top_pct=100,
            max_new_tokens=1,
            temperature=0.0,
            top_p=0.0,
            top_k=0,
            _env_file=None,  # type: ignore[call-arg]
        )
        assert cfg.dtr_gamma == pytest.approx(0.0)
        assert cfg.dtr_rho == pytest.approx(1.0)
        assert cfg.thinkn_n == 1
        assert cfg.thinkn_top_pct == 100

    def test_analyzer_dtype_valid_values(self) -> None:
        for dtype in ("float16", "bfloat16", "float32"):
            cfg = ThinkDeepConfig(analyzer_dtype=dtype, _env_file=None)  # type: ignore[call-arg]
            assert cfg.analyzer_dtype == dtype


# ---------------------------------------------------------------------------
# ThinkDeepConfig: properties
# ---------------------------------------------------------------------------


class TestThinkDeepConfigProperties:
    """Tests for computed properties."""

    def test_effective_serve_model_falls_back_to_base(self) -> None:
        cfg = ThinkDeepConfig(
            base_model_id="base/model",
            serve_model_id="",
            _env_file=None,  # type: ignore[call-arg]
        )
        assert cfg.effective_serve_model == "base/model"

    def test_effective_serve_model_uses_override(self) -> None:
        cfg = ThinkDeepConfig(
            base_model_id="base/model",
            serve_model_id="serve/model",
            _env_file=None,  # type: ignore[call-arg]
        )
        assert cfg.effective_serve_model == "serve/model"

    def test_effective_analyze_model_falls_back_to_base(self) -> None:
        cfg = ThinkDeepConfig(
            base_model_id="base/model",
            analyze_model_id="",
            _env_file=None,  # type: ignore[call-arg]
        )
        assert cfg.effective_analyze_model == "base/model"

    def test_effective_analyze_model_uses_override(self) -> None:
        cfg = ThinkDeepConfig(
            base_model_id="base/model",
            analyze_model_id="analyze/model",
            _env_file=None,  # type: ignore[call-arg]
        )
        assert cfg.effective_analyze_model == "analyze/model"
