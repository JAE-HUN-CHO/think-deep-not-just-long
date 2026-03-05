"""MLX-LM server serving backend for Apple Silicon."""

from __future__ import annotations

import logging
import shutil
import subprocess
import time

from think_deep.serving.base import GenerationResult, ServingBackend
from think_deep.serving.client import OpenAIClient

logger = logging.getLogger("think_deep.serving.mlx")

_STARTUP_POLL_INTERVAL = 0.5
_STARTUP_TIMEOUT = 60.0


class MLXBackend(ServingBackend):
    """MLX-LM server backend for Apple Silicon.

    Launches ``mlx_lm.server`` as a subprocess and communicates via
    the OpenAI-compatible HTTP API.
    """

    def __init__(
        self,
        model_id: str,
        host: str = "127.0.0.1",
        port: int = 8080,
        extra_args: str = "",
    ) -> None:
        self._model_id = model_id
        self._host = host
        self._port = port
        self._extra_args = extra_args
        self._process: subprocess.Popen[bytes] | None = None
        self._client = OpenAIClient(base_url=f"http://{host}:{port}")

    @property
    def name(self) -> str:
        return "mlx-lm"

    def start(self) -> None:
        """Launch the MLX-LM server subprocess."""
        if not shutil.which("mlx_lm.server") and not _mlx_lm_importable():
            raise RuntimeError(
                "mlx-lm is not installed. Install with: pip install 'think-deep[mlx]'"
            )

        cmd: list[str] = [
            "python", "-m", "mlx_lm.server",
            "--model", self._model_id,
            "--host", self._host,
            "--port", str(self._port),
        ]
        if self._extra_args:
            cmd.extend(self._extra_args.split())

        logger.info("Starting MLX-LM server: %s", " ".join(cmd))
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Wait for server to become healthy
        if not self._wait_for_health():
            self.shutdown()
            raise RuntimeError(
                f"MLX-LM server failed to start within {_STARTUP_TIMEOUT}s. "
                "Check model ID and MLX installation."
            )

        logger.info("MLX-LM server ready on %s:%d", self._host, self._port)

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
        """Generate text via the MLX-LM server."""
        if not self.health():
            raise RuntimeError("MLX-LM server is not running. Call start() first.")

        return self._client.send_completion(
            prompt=prompt,
            model=self._model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )

    def health(self) -> bool:
        """Check if the MLX-LM server process is alive and responding."""
        if self._process is None or self._process.poll() is not None:
            return False
        return self._client.check_health()

    def shutdown(self) -> None:
        """Terminate the MLX-LM server subprocess."""
        if self._process is not None:
            logger.info("Shutting down MLX-LM server (pid=%d)", self._process.pid)
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logger.warning("MLX-LM server did not terminate, killing")
                self._process.kill()
                self._process.wait(timeout=5)
            self._process = None

        logger.info("MLXBackend shut down")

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


def _mlx_lm_importable() -> bool:
    """Check if mlx_lm can be imported."""
    try:
        import importlib.util

        return importlib.util.find_spec("mlx_lm") is not None
    except (ImportError, ModuleNotFoundError):
        return False
