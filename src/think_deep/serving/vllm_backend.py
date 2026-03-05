"""vLLM server serving backend for GPU and CPU inference."""

from __future__ import annotations

import logging
import subprocess
import time

from think_deep.serving.base import GenerationResult, ServingBackend
from think_deep.serving.client import OpenAIClient

logger = logging.getLogger("think_deep.serving.vllm")

_STARTUP_POLL_INTERVAL = 1.0
_STARTUP_TIMEOUT = 120.0


class VLLMBackend(ServingBackend):
    """vLLM server backend for GPU (CUDA) and CPU inference.

    Launches ``vllm.entrypoints.openai.api_server`` as a subprocess
    and communicates via the OpenAI-compatible HTTP API.
    """

    def __init__(
        self,
        model_id: str,
        host: str = "127.0.0.1",
        port: int = 8000,
        dtype: str = "auto",
        gpu_memory_utilization: float = 0.9,
        device: str = "auto",
        extra_args: str = "",
    ) -> None:
        self._model_id = model_id
        self._host = host
        self._port = port
        self._dtype = dtype
        self._gpu_memory_utilization = gpu_memory_utilization
        self._device = device
        self._extra_args = extra_args
        self._process: subprocess.Popen[bytes] | None = None
        self._client = OpenAIClient(base_url=f"http://{host}:{port}")

    @property
    def name(self) -> str:
        return "vllm"

    def start(self) -> None:
        """Launch the vLLM server subprocess."""
        if not _vllm_importable():
            raise RuntimeError(
                "vLLM is not installed. Install with: pip install 'think-deep[vllm]'"
            )

        cmd: list[str] = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", self._model_id,
            "--host", self._host,
            "--port", str(self._port),
            "--dtype", self._dtype,
        ]

        if self._device == "cpu":
            cmd.extend(["--device", "cpu"])
        else:
            cmd.extend([
                "--gpu-memory-utilization", str(self._gpu_memory_utilization),
            ])

        if self._extra_args:
            cmd.extend(self._extra_args.split())

        logger.info("Starting vLLM server: %s", " ".join(cmd))
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Wait for server to become healthy
        if not self._wait_for_health():
            self.shutdown()
            raise RuntimeError(
                f"vLLM server failed to start within {_STARTUP_TIMEOUT}s. "
                "Check model ID, GPU availability, and vLLM installation."
            )

        logger.info("vLLM server ready on %s:%d", self._host, self._port)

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
        """Generate text via the vLLM server."""
        if not self.health():
            raise RuntimeError("vLLM server is not running. Call start() first.")

        return self._client.send_completion(
            prompt=prompt,
            model=self._model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )

    def health(self) -> bool:
        """Check if the vLLM server process is alive and responding."""
        if self._process is None or self._process.poll() is not None:
            return False
        return self._client.check_health()

    def shutdown(self) -> None:
        """Terminate the vLLM server subprocess."""
        if self._process is not None:
            logger.info("Shutting down vLLM server (pid=%d)", self._process.pid)
            self._process.terminate()
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                logger.warning("vLLM server did not terminate, killing")
                self._process.kill()
                self._process.wait(timeout=5)
            self._process = None

        logger.info("VLLMBackend shut down")

    def _wait_for_health(self) -> bool:
        """Poll the server until it responds or timeout is reached."""
        deadline = time.monotonic() + _STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            # Check if process crashed
            if self._process is not None and self._process.poll() is not None:
                return False
            if self._client.check_health():
                return True
            time.sleep(_STARTUP_POLL_INTERVAL)
        return False


def _vllm_importable() -> bool:
    """Check if vllm can be imported."""
    try:
        import importlib.util

        return importlib.util.find_spec("vllm") is not None
    except (ImportError, ModuleNotFoundError):
        return False
