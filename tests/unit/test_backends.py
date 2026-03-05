"""Unit tests for MLX and vLLM serving backends (mocked subprocess)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from think_deep.serving.mlx_backend import MLXBackend, _mlx_lm_importable
from think_deep.serving.vllm_backend import VLLMBackend, _vllm_importable


# ---------------------------------------------------------------------------
# MLXBackend
# ---------------------------------------------------------------------------

class TestMLXBackendInit:
    def test_name(self) -> None:
        b = MLXBackend("test-model")
        assert b.name == "mlx-lm"

    def test_defaults(self) -> None:
        b = MLXBackend("m")
        assert b._model_id == "m"
        assert b._host == "127.0.0.1"
        assert b._port == 8080

    def test_custom_params(self) -> None:
        b = MLXBackend("m", host="0.0.0.0", port=9090, extra_args="--arg1 val")
        assert b._host == "0.0.0.0"
        assert b._port == 9090
        assert b._extra_args == "--arg1 val"


class TestMLXBackendHealth:
    def test_health_no_process(self) -> None:
        b = MLXBackend("m")
        assert b.health() is False

    def test_health_process_dead(self) -> None:
        b = MLXBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = 1  # exited
        assert b.health() is False

    def test_health_process_alive_server_up(self) -> None:
        b = MLXBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = None  # running
        b._client = MagicMock()
        b._client.check_health.return_value = True
        assert b.health() is True

    def test_health_process_alive_server_down(self) -> None:
        b = MLXBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = None
        b._client = MagicMock()
        b._client.check_health.return_value = False
        assert b.health() is False


class TestMLXBackendShutdown:
    def test_shutdown_no_process(self) -> None:
        b = MLXBackend("m")
        b.shutdown()  # should not raise

    def test_shutdown_terminates(self) -> None:
        b = MLXBackend("m")
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        b._process = mock_proc
        b.shutdown()
        mock_proc.terminate.assert_called_once()
        assert b._process is None

    def test_shutdown_kills_on_timeout(self) -> None:
        import subprocess
        b = MLXBackend("m")
        mock_proc = MagicMock()
        mock_proc.pid = 99
        mock_proc.wait.side_effect = [subprocess.TimeoutExpired("cmd", 10), None]
        b._process = mock_proc
        b.shutdown()
        mock_proc.kill.assert_called_once()
        assert b._process is None


class TestMLXBackendStart:
    def test_start_not_installed(self) -> None:
        b = MLXBackend("m")
        with patch("shutil.which", return_value=None), \
             patch("think_deep.serving.mlx_backend._mlx_lm_importable", return_value=False):
            with pytest.raises(RuntimeError, match="mlx-lm is not installed"):
                b.start()

    def test_start_launches_process(self) -> None:
        b = MLXBackend("test-model", extra_args="--trust-remote-code")
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        with patch("shutil.which", return_value="/usr/bin/mlx_lm.server"), \
             patch("subprocess.Popen", return_value=mock_proc) as mock_popen, \
             patch.object(b, "_wait_for_health", return_value=True):
            b.start()
        cmd = mock_popen.call_args[0][0]
        assert "--model" in cmd
        assert "test-model" in cmd
        assert "--trust-remote-code" in cmd

    def test_start_server_fails_to_start(self) -> None:
        b = MLXBackend("m")
        mock_proc = MagicMock()
        mock_proc.pid = 1
        with patch("shutil.which", return_value="/usr/bin/mlx_lm.server"), \
             patch("subprocess.Popen", return_value=mock_proc), \
             patch.object(b, "_wait_for_health", return_value=False):
            with pytest.raises(RuntimeError, match="failed to start"):
                b.start()


class TestMLXBackendGenerate:
    def test_generate_when_unhealthy(self) -> None:
        b = MLXBackend("m")
        with pytest.raises(RuntimeError, match="not running"):
            b.generate("hello")

    def test_generate_delegates_to_client(self) -> None:
        from think_deep.serving.base import GenerationResult
        b = MLXBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = None
        expected = GenerationResult(text="world", token_ids=[], num_tokens=1, finish_reason="stop")
        b._client = MagicMock()
        b._client.check_health.return_value = True
        b._client.send_completion.return_value = expected
        result = b.generate("hello", max_tokens=10)
        assert result.text == "world"


class TestMLXBackendWaitForHealth:
    def test_process_crashes_returns_false(self) -> None:
        b = MLXBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = 1  # crashed
        b._client = MagicMock()
        assert b._wait_for_health() is False

    def test_health_check_succeeds(self) -> None:
        b = MLXBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = None
        b._client = MagicMock()
        b._client.check_health.return_value = True
        assert b._wait_for_health() is True


class TestMlxLmImportable:
    def test_importable(self) -> None:
        result = _mlx_lm_importable()
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# VLLMBackend
# ---------------------------------------------------------------------------

class TestVLLMBackendInit:
    def test_name(self) -> None:
        b = VLLMBackend("test-model")
        assert b.name == "vllm"

    def test_defaults(self) -> None:
        b = VLLMBackend("m")
        assert b._port == 8000
        assert b._dtype == "auto"
        assert b._gpu_memory_utilization == 0.9

    def test_custom_params(self) -> None:
        b = VLLMBackend("m", port=9000, dtype="float16", device="cpu")
        assert b._port == 9000
        assert b._dtype == "float16"
        assert b._device == "cpu"


class TestVLLMBackendHealth:
    def test_health_no_process(self) -> None:
        b = VLLMBackend("m")
        assert b.health() is False

    def test_health_process_dead(self) -> None:
        b = VLLMBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = 1
        assert b.health() is False

    def test_health_process_alive_server_up(self) -> None:
        b = VLLMBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = None
        b._client = MagicMock()
        b._client.check_health.return_value = True
        assert b.health() is True


class TestVLLMBackendShutdown:
    def test_shutdown_no_process(self) -> None:
        b = VLLMBackend("m")
        b.shutdown()

    def test_shutdown_terminates(self) -> None:
        b = VLLMBackend("m")
        mock_proc = MagicMock()
        mock_proc.pid = 555
        b._process = mock_proc
        b.shutdown()
        mock_proc.terminate.assert_called_once()
        assert b._process is None

    def test_shutdown_kills_on_timeout(self) -> None:
        import subprocess
        b = VLLMBackend("m")
        mock_proc = MagicMock()
        mock_proc.pid = 77
        mock_proc.wait.side_effect = [subprocess.TimeoutExpired("cmd", 15), None]
        b._process = mock_proc
        b.shutdown()
        mock_proc.kill.assert_called_once()


class TestVLLMBackendStart:
    def test_start_not_installed(self) -> None:
        b = VLLMBackend("m")
        with patch("think_deep.serving.vllm_backend._vllm_importable", return_value=False):
            with pytest.raises(RuntimeError, match="vLLM is not installed"):
                b.start()

    def test_start_gpu_mode(self) -> None:
        b = VLLMBackend("model", device="auto")
        mock_proc = MagicMock()
        with patch("think_deep.serving.vllm_backend._vllm_importable", return_value=True), \
             patch("subprocess.Popen", return_value=mock_proc) as mock_popen, \
             patch.object(b, "_wait_for_health", return_value=True):
            b.start()
        cmd = mock_popen.call_args[0][0]
        assert "--gpu-memory-utilization" in cmd

    def test_start_cpu_mode(self) -> None:
        b = VLLMBackend("model", device="cpu", extra_args="--max-model-len 2048")
        mock_proc = MagicMock()
        with patch("think_deep.serving.vllm_backend._vllm_importable", return_value=True), \
             patch("subprocess.Popen", return_value=mock_proc) as mock_popen, \
             patch.object(b, "_wait_for_health", return_value=True):
            b.start()
        cmd = mock_popen.call_args[0][0]
        assert "--device" in cmd
        assert "cpu" in cmd
        assert "--max-model-len" in cmd

    def test_start_fails(self) -> None:
        b = VLLMBackend("m")
        mock_proc = MagicMock()
        mock_proc.pid = 1
        with patch("think_deep.serving.vllm_backend._vllm_importable", return_value=True), \
             patch("subprocess.Popen", return_value=mock_proc), \
             patch.object(b, "_wait_for_health", return_value=False):
            with pytest.raises(RuntimeError, match="failed to start"):
                b.start()


class TestVLLMBackendGenerate:
    def test_generate_when_unhealthy(self) -> None:
        b = VLLMBackend("m")
        with pytest.raises(RuntimeError, match="not running"):
            b.generate("hello")

    def test_generate_delegates_to_client(self) -> None:
        from think_deep.serving.base import GenerationResult
        b = VLLMBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = None
        expected = GenerationResult(text="output", token_ids=[], num_tokens=1, finish_reason="stop")
        b._client = MagicMock()
        b._client.check_health.return_value = True
        b._client.send_completion.return_value = expected
        result = b.generate("prompt", max_tokens=50)
        assert result.text == "output"


class TestVLLMBackendWaitForHealth:
    def test_process_crashes_returns_false(self) -> None:
        b = VLLMBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = 1
        b._client = MagicMock()
        assert b._wait_for_health() is False

    def test_health_check_succeeds(self) -> None:
        b = VLLMBackend("m")
        b._process = MagicMock()
        b._process.poll.return_value = None
        b._client = MagicMock()
        b._client.check_health.return_value = True
        assert b._wait_for_health() is True


class TestVllmImportable:
    def test_importable(self) -> None:
        result = _vllm_importable()
        assert isinstance(result, bool)
