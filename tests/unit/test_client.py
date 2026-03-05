"""Unit tests for the OpenAI-compatible HTTP client."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from think_deep.serving.base import GenerationResult
from think_deep.serving.client import OpenAIClient, _parse_completion_response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(
    *,
    status_code: int = 200,
    json_data: dict | None = None,
) -> MagicMock:
    """Return a fake httpx.Response."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    if json_data is not None:
        resp.json.return_value = json_data
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            message=f"HTTP {status_code}",
            request=MagicMock(),
            response=resp,
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


def _minimal_completion_response(
    text: str = "Hello world",
    finish_reason: str = "stop",
    completion_tokens: int = 2,
) -> dict:
    """Minimal valid OpenAI completion response body."""
    return {
        "choices": [
            {
                "text": text,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": completion_tokens,
            "total_tokens": 7,
        },
    }


# ---------------------------------------------------------------------------
# OpenAIClient.__init__
# ---------------------------------------------------------------------------

class TestOpenAIClientInit:
    def test_trailing_slash_stripped(self) -> None:
        client = OpenAIClient("http://localhost:8080/")
        assert client._base_url == "http://localhost:8080"

    def test_no_trailing_slash_unchanged(self) -> None:
        client = OpenAIClient("http://localhost:8080")
        assert client._base_url == "http://localhost:8080"

    def test_default_timeout(self) -> None:
        client = OpenAIClient("http://localhost:8080")
        assert client._timeout == 120.0

    def test_custom_timeout(self) -> None:
        client = OpenAIClient("http://localhost:8080", timeout=30.0)
        assert client._timeout == 30.0


# ---------------------------------------------------------------------------
# OpenAIClient.send_completion — happy path
# ---------------------------------------------------------------------------

class TestSendCompletionSuccess:
    def _make_client(self) -> OpenAIClient:
        return OpenAIClient("http://localhost:8080")

    @patch("think_deep.serving.client.httpx.Client")
    def test_returns_generation_result(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response("The answer is 42", completion_tokens=4))
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("What is 6*7?", model="test-model")

        assert isinstance(result, GenerationResult)
        assert result.text == "The answer is 42"
        assert result.finish_reason == "stop"

    @patch("think_deep.serving.client.httpx.Client")
    def test_correct_url(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response())
        http = mock_client_cls.return_value.__enter__.return_value
        http.post.return_value = resp

        self._make_client().send_completion("prompt", model="m")

        call_args = http.post.call_args
        assert call_args[0][0] == "http://localhost:8080/v1/completions"

    @patch("think_deep.serving.client.httpx.Client")
    def test_json_body_defaults(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response())
        http = mock_client_cls.return_value.__enter__.return_value
        http.post.return_value = resp

        self._make_client().send_completion("my prompt", model="my-model")

        _, kwargs = http.post.call_args
        payload = kwargs["json"]
        assert payload["model"] == "my-model"
        assert payload["prompt"] == "my prompt"
        assert payload["max_tokens"] == 512
        assert payload["temperature"] == 0.6
        assert payload["top_p"] == 0.95
        assert "seed" not in payload

    @patch("think_deep.serving.client.httpx.Client")
    def test_json_body_custom_params(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response())
        http = mock_client_cls.return_value.__enter__.return_value
        http.post.return_value = resp

        self._make_client().send_completion(
            "prompt",
            model="m",
            max_tokens=256,
            temperature=0.1,
            top_p=0.9,
            seed=99,
        )

        _, kwargs = http.post.call_args
        payload = kwargs["json"]
        assert payload["max_tokens"] == 256
        assert payload["temperature"] == 0.1
        assert payload["top_p"] == 0.9
        assert payload["seed"] == 99

    @patch("think_deep.serving.client.httpx.Client")
    def test_seed_none_not_in_payload(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response())
        http = mock_client_cls.return_value.__enter__.return_value
        http.post.return_value = resp

        self._make_client().send_completion("p", model="m", seed=None)

        _, kwargs = http.post.call_args
        assert "seed" not in kwargs["json"]

    @patch("think_deep.serving.client.httpx.Client")
    def test_seed_value_included_in_payload(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response())
        http = mock_client_cls.return_value.__enter__.return_value
        http.post.return_value = resp

        self._make_client().send_completion("p", model="m", seed=42)

        _, kwargs = http.post.call_args
        assert kwargs["json"]["seed"] == 42

    @patch("think_deep.serving.client.httpx.Client")
    def test_client_created_with_correct_timeout(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response())
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        OpenAIClient("http://localhost:8080", timeout=45.0).send_completion("p", model="m")

        mock_client_cls.assert_called_once_with(timeout=45.0)

    @patch("think_deep.serving.client.httpx.Client")
    def test_raise_for_status_called(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response())
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        self._make_client().send_completion("p", model="m")

        resp.raise_for_status.assert_called_once()

    @patch("think_deep.serving.client.httpx.Client")
    def test_num_tokens_from_usage(self, mock_client_cls: MagicMock) -> None:
        data = _minimal_completion_response("one two three", completion_tokens=3)
        resp = _make_response(json_data=data)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        assert result.num_tokens == 3

    @patch("think_deep.serving.client.httpx.Client")
    def test_num_tokens_fallback_to_word_count_when_zero(self, mock_client_cls: MagicMock) -> None:
        data = _minimal_completion_response("one two three four", completion_tokens=0)
        resp = _make_response(json_data=data)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        # Falls back to len(text.split()) == 4
        assert result.num_tokens == 4

    @patch("think_deep.serving.client.httpx.Client")
    def test_metadata_contains_raw_usage(self, mock_client_cls: MagicMock) -> None:
        data = _minimal_completion_response()
        resp = _make_response(json_data=data)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        assert "raw_usage" in result.metadata
        assert result.metadata["raw_usage"] == data["usage"]

    @patch("think_deep.serving.client.httpx.Client")
    def test_token_ids_empty_when_no_logprobs(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=_minimal_completion_response())
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        assert result.token_ids == []

    @patch("think_deep.serving.client.httpx.Client")
    def test_token_ids_from_logprobs(self, mock_client_cls: MagicMock) -> None:
        data = _minimal_completion_response()
        data["choices"][0]["logprobs"] = {"tokens": ["Hello", "world"], "token_ids": [15496, 995]}
        resp = _make_response(json_data=data)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        assert result.token_ids == [15496, 995]

    @patch("think_deep.serving.client.httpx.Client")
    def test_logprobs_present_but_no_token_ids_key(self, mock_client_cls: MagicMock) -> None:
        data = _minimal_completion_response()
        data["choices"][0]["logprobs"] = {"tokens": ["Hello", "world"]}
        resp = _make_response(json_data=data)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        assert result.token_ids == []

    @patch("think_deep.serving.client.httpx.Client")
    def test_missing_usage_field_defaults_to_word_count(self, mock_client_cls: MagicMock) -> None:
        data = {"choices": [{"text": "one two", "finish_reason": "stop"}]}
        resp = _make_response(json_data=data)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        assert result.num_tokens == 2

    @patch("think_deep.serving.client.httpx.Client")
    def test_missing_text_defaults_to_empty_string(self, mock_client_cls: MagicMock) -> None:
        data = {"choices": [{"finish_reason": "stop"}], "usage": {"completion_tokens": 0}}
        resp = _make_response(json_data=data)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        assert result.text == ""

    @patch("think_deep.serving.client.httpx.Client")
    def test_missing_finish_reason_defaults_to_unknown(self, mock_client_cls: MagicMock) -> None:
        data = {"choices": [{"text": "hi"}], "usage": {"completion_tokens": 1}}
        resp = _make_response(json_data=data)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        result = self._make_client().send_completion("p", model="m")

        assert result.finish_reason == "unknown"


# ---------------------------------------------------------------------------
# OpenAIClient.send_completion — error handling
# ---------------------------------------------------------------------------

class TestSendCompletionErrors:
    def _make_client(self) -> OpenAIClient:
        return OpenAIClient("http://localhost:8080")

    @patch("think_deep.serving.client.httpx.Client")
    def test_connect_error_propagates(self, mock_client_cls: MagicMock) -> None:
        mock_client_cls.return_value.__enter__.return_value.post.side_effect = httpx.ConnectError("refused")

        with pytest.raises(httpx.ConnectError):
            self._make_client().send_completion("p", model="m")

    @patch("think_deep.serving.client.httpx.Client")
    def test_http_status_error_on_500(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(status_code=500)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        with pytest.raises(httpx.HTTPStatusError):
            self._make_client().send_completion("p", model="m")

    @patch("think_deep.serving.client.httpx.Client")
    def test_http_status_error_on_422(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(status_code=422)
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        with pytest.raises(httpx.HTTPStatusError):
            self._make_client().send_completion("p", model="m")

    @patch("think_deep.serving.client.httpx.Client")
    def test_value_error_on_empty_choices(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data={"choices": [], "usage": {}})
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        with pytest.raises(ValueError, match="Failed to parse"):
            self._make_client().send_completion("p", model="m")

    @patch("think_deep.serving.client.httpx.Client")
    def test_value_error_on_missing_choices_key(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data={"usage": {}})
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        with pytest.raises(ValueError, match="Failed to parse"):
            self._make_client().send_completion("p", model="m")

    @patch("think_deep.serving.client.httpx.Client")
    def test_value_error_on_none_response(self, mock_client_cls: MagicMock) -> None:
        resp = _make_response(json_data=None)
        resp.json.return_value = None
        resp.raise_for_status.return_value = None
        mock_client_cls.return_value.__enter__.return_value.post.return_value = resp

        with pytest.raises((ValueError, TypeError)):
            self._make_client().send_completion("p", model="m")


# ---------------------------------------------------------------------------
# OpenAIClient.check_health
# ---------------------------------------------------------------------------

class TestCheckHealth:
    def _make_client(self) -> OpenAIClient:
        return OpenAIClient("http://localhost:8080")

    @patch("think_deep.serving.client.httpx.Client")
    def test_returns_true_on_200(self, mock_client_cls: MagicMock) -> None:
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 200
        mock_client_cls.return_value.__enter__.return_value.get.return_value = resp

        assert self._make_client().check_health() is True

    @patch("think_deep.serving.client.httpx.Client")
    def test_returns_false_on_non_200(self, mock_client_cls: MagicMock) -> None:
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 503
        mock_client_cls.return_value.__enter__.return_value.get.return_value = resp

        assert self._make_client().check_health() is False

    @patch("think_deep.serving.client.httpx.Client")
    def test_returns_false_on_connect_error(self, mock_client_cls: MagicMock) -> None:
        mock_client_cls.return_value.__enter__.return_value.get.side_effect = httpx.ConnectError("refused")

        assert self._make_client().check_health() is False

    @patch("think_deep.serving.client.httpx.Client")
    def test_returns_false_on_timeout(self, mock_client_cls: MagicMock) -> None:
        mock_client_cls.return_value.__enter__.return_value.get.side_effect = httpx.TimeoutException("timeout")

        assert self._make_client().check_health() is False

    @patch("think_deep.serving.client.httpx.Client")
    def test_correct_url_queried(self, mock_client_cls: MagicMock) -> None:
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 200
        http = mock_client_cls.return_value.__enter__.return_value
        http.get.return_value = resp

        self._make_client().check_health()

        http.get.assert_called_once_with("http://localhost:8080/v1/models")

    @patch("think_deep.serving.client.httpx.Client")
    def test_health_check_uses_fixed_5s_timeout(self, mock_client_cls: MagicMock) -> None:
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 200
        mock_client_cls.return_value.__enter__.return_value.get.return_value = resp

        # Even if the client was constructed with a different timeout, the health
        # check always uses 5.0 seconds.
        OpenAIClient("http://localhost:8080", timeout=99.0).check_health()

        mock_client_cls.assert_called_once_with(timeout=5.0)

    @patch("think_deep.serving.client.httpx.Client")
    def test_returns_false_on_404(self, mock_client_cls: MagicMock) -> None:
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 404
        mock_client_cls.return_value.__enter__.return_value.get.return_value = resp

        assert self._make_client().check_health() is False


# ---------------------------------------------------------------------------
# _parse_completion_response (tested directly for full coverage)
# ---------------------------------------------------------------------------

class TestParseCompletionResponse:
    def test_full_response_parsed(self) -> None:
        data = _minimal_completion_response("result text", finish_reason="length", completion_tokens=5)
        result = _parse_completion_response(data)

        assert result.text == "result text"
        assert result.finish_reason == "length"
        assert result.num_tokens == 5
        assert result.token_ids == []

    def test_logprobs_with_token_ids(self) -> None:
        data = _minimal_completion_response("hi")
        data["choices"][0]["logprobs"] = {"tokens": ["hi"], "token_ids": [71]}
        result = _parse_completion_response(data)
        assert result.token_ids == [71]

    def test_logprobs_without_tokens_key_skipped(self) -> None:
        data = _minimal_completion_response("hi")
        data["choices"][0]["logprobs"] = {"text_offset": [0]}
        result = _parse_completion_response(data)
        assert result.token_ids == []

    def test_empty_choices_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Failed to parse"):
            _parse_completion_response({"choices": []})

    def test_missing_choices_key_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Failed to parse"):
            _parse_completion_response({})

    def test_choices_none_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Failed to parse"):
            _parse_completion_response({"choices": None})

    def test_num_tokens_word_count_fallback(self) -> None:
        data = {"choices": [{"text": "a b c d", "finish_reason": "stop"}], "usage": {"completion_tokens": 0}}
        result = _parse_completion_response(data)
        assert result.num_tokens == 4

    def test_metadata_raw_usage_preserved(self) -> None:
        usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
        data = {"choices": [{"text": "ok", "finish_reason": "stop"}], "usage": usage}
        result = _parse_completion_response(data)
        assert result.metadata["raw_usage"] == usage
