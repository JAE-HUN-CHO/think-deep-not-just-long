"""OpenAI-compatible HTTP client for MLX-LM and vLLM servers."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from think_deep.serving.base import GenerationResult

logger = logging.getLogger("think_deep.serving.client")

_DEFAULT_TIMEOUT = 120.0


class OpenAIClient:
    """HTTP client for OpenAI-compatible completion endpoints.

    Works with any server exposing the ``/v1/completions`` endpoint,
    including MLX-LM and vLLM.
    """

    def __init__(self, base_url: str, timeout: float = _DEFAULT_TIMEOUT) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def send_completion(
        self,
        prompt: str,
        model: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int | None = None,
    ) -> GenerationResult:
        """Send a completion request and parse the response.

        Raises:
            httpx.ConnectError: If the server is unreachable.
            httpx.HTTPStatusError: If the server returns an error status.
            ValueError: If the response cannot be parsed.
        """
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if seed is not None:
            payload["seed"] = seed

        url = f"{self._base_url}/v1/completions"
        logger.debug("POST %s payload=%s", url, payload)

        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()

        data = response.json()
        return _parse_completion_response(data)

    def check_health(self) -> bool:
        """Check if the server is reachable via GET /v1/models."""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self._base_url}/v1/models")
                return resp.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException):
            return False


def _parse_completion_response(data: dict[str, Any]) -> GenerationResult:
    """Parse an OpenAI-compatible completion response into GenerationResult."""
    try:
        choice = data["choices"][0]
        text = choice.get("text", "")
        finish_reason = choice.get("finish_reason", "unknown")

        usage = data.get("usage", {})
        completion_tokens = usage.get("completion_tokens", 0)

        # Token IDs are not always available in the OpenAI response format.
        # Some servers include them in logprobs; default to empty list.
        token_ids: list[int] = []
        logprobs = choice.get("logprobs")
        if logprobs is not None and "tokens" in logprobs:
            token_ids = logprobs.get("token_ids", [])

        return GenerationResult(
            text=text,
            token_ids=token_ids,
            num_tokens=completion_tokens or len(text.split()),
            finish_reason=finish_reason,
            metadata={"raw_usage": usage},
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Failed to parse completion response: {exc}") from exc
