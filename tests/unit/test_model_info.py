"""Tests for model/info.py - ModelInfo dataclass and get_model_info()."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from think_deep.model.info import ModelInfo, get_model_info


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_mock_config(
    num_hidden_layers: int | None = 32,
    n_layer: int | None = None,
    num_layers: int | None = None,
    hidden_size: int | None = 4096,
    n_embd: int | None = None,
    vocab_size: int = 32000,
    tie_word_embeddings: bool = True,
    model_type: str = "llama",
) -> MagicMock:
    """Build a mock HuggingFace config object with the given attributes."""
    config = MagicMock()

    # getattr fallback: only set attributes that were explicitly provided
    # so that getattr(..., default) falls through to the default correctly.
    # We use spec-free MagicMock and configure __getattr__ via side_effect
    # to simulate missing attributes.

    # Build the attribute map that should exist on the config
    attrs: dict[str, object] = {"vocab_size": vocab_size}

    if num_hidden_layers is not None:
        attrs["num_hidden_layers"] = num_hidden_layers
    if n_layer is not None:
        attrs["n_layer"] = n_layer
    if num_layers is not None:
        attrs["num_layers"] = num_layers
    if hidden_size is not None:
        attrs["hidden_size"] = hidden_size
    if n_embd is not None:
        attrs["n_embd"] = n_embd
    if tie_word_embeddings is not None:
        attrs["tie_word_embeddings"] = tie_word_embeddings
    if model_type is not None:
        attrs["model_type"] = model_type

    # Use getattr side_effect to simulate real attribute access
    def fake_getattr(name: str, default: object = None) -> object:
        if name in attrs:
            return attrs[name]
        return default

    # MagicMock's attribute access goes through __getattr__ for missing ones,
    # but we need to override the built-in getattr() behaviour used by the
    # implementation.  The implementation calls Python's built-in getattr()
    # which internally calls __getattribute__ then __getattr__.  We set
    # configure_mock so that known attrs are real attributes.
    config.configure_mock(**attrs)
    return config


# ---------------------------------------------------------------------------
# ModelInfo dataclass tests
# ---------------------------------------------------------------------------


class TestModelInfo:
    """Tests for the ModelInfo frozen dataclass."""

    def test_creation_stores_all_fields(self) -> None:
        """ModelInfo stores every field passed to it."""
        info = ModelInfo(
            model_id="test/model",
            num_layers=32,
            hidden_size=4096,
            vocab_size=32000,
            tie_word_embeddings=True,
            model_type="llama",
        )
        assert info.model_id == "test/model"
        assert info.num_layers == 32
        assert info.hidden_size == 4096
        assert info.vocab_size == 32000
        assert info.tie_word_embeddings is True
        assert info.model_type == "llama"

    def test_is_frozen(self) -> None:
        """ModelInfo is immutable."""
        info = ModelInfo(
            model_id="x",
            num_layers=1,
            hidden_size=64,
            vocab_size=1000,
            tie_word_embeddings=False,
            model_type="gpt2",
        )
        with pytest.raises((AttributeError, TypeError)):
            info.num_layers = 99  # type: ignore[misc]

    def test_equality(self) -> None:
        """Two ModelInfo instances with equal fields are equal."""
        kwargs = dict(
            model_id="a/b",
            num_layers=4,
            hidden_size=256,
            vocab_size=5000,
            tie_word_embeddings=True,
            model_type="bert",
        )
        assert ModelInfo(**kwargs) == ModelInfo(**kwargs)

    def test_inequality(self) -> None:
        """ModelInfo instances with different fields are not equal."""
        base = dict(
            model_id="a/b",
            num_layers=4,
            hidden_size=256,
            vocab_size=5000,
            tie_word_embeddings=True,
            model_type="bert",
        )
        info1 = ModelInfo(**base)
        info2 = ModelInfo(**{**base, "num_layers": 8})
        assert info1 != info2


# ---------------------------------------------------------------------------
# get_model_info tests
# ---------------------------------------------------------------------------


class TestGetModelInfo:
    """Tests for get_model_info() with AutoConfig mocked."""

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_returns_model_info_instance(self, mock_from_pretrained: MagicMock) -> None:
        """get_model_info returns a ModelInfo dataclass."""
        mock_from_pretrained.return_value = make_mock_config()
        result = get_model_info("test/model")
        assert isinstance(result, ModelInfo)

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_model_id_passed_through(self, mock_from_pretrained: MagicMock) -> None:
        """The model_id argument is stored verbatim in the result."""
        mock_from_pretrained.return_value = make_mock_config()
        result = get_model_info("meta-llama/Llama-3-8B")
        assert result.model_id == "meta-llama/Llama-3-8B"

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_calls_from_pretrained_with_model_id_and_revision(
        self, mock_from_pretrained: MagicMock
    ) -> None:
        """AutoConfig.from_pretrained is called with the right arguments."""
        mock_from_pretrained.return_value = make_mock_config()
        get_model_info("some/model", revision="v1.0")
        mock_from_pretrained.assert_called_once_with("some/model", revision="v1.0")

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_default_revision_is_main(self, mock_from_pretrained: MagicMock) -> None:
        """Default revision passed to AutoConfig is 'main'."""
        mock_from_pretrained.return_value = make_mock_config()
        get_model_info("some/model")
        mock_from_pretrained.assert_called_once_with("some/model", revision="main")

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_num_layers_from_num_hidden_layers(
        self, mock_from_pretrained: MagicMock
    ) -> None:
        """num_hidden_layers is the primary source for num_layers."""
        mock_from_pretrained.return_value = make_mock_config(num_hidden_layers=24)
        result = get_model_info("m")
        assert result.num_layers == 24

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_num_layers_falls_back_to_n_layer(
        self, mock_from_pretrained: MagicMock
    ) -> None:
        """n_layer is used when num_hidden_layers is absent."""
        config = MagicMock(spec=[])  # no attributes by default
        config.n_layer = 12
        config.vocab_size = 50257
        config.tie_word_embeddings = False
        config.model_type = "gpt2"
        # Simulate missing num_hidden_layers: getattr returns n_layer fallback
        mock_from_pretrained.return_value = config
        result = get_model_info("gpt2")
        assert result.num_layers == 12

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_num_layers_falls_back_to_num_layers_attr(
        self, mock_from_pretrained: MagicMock
    ) -> None:
        """num_layers config attribute is used when num_hidden_layers and n_layer are absent."""
        config = MagicMock(spec=[])
        config.num_layers = 6
        config.vocab_size = 10000
        config.tie_word_embeddings = True
        config.model_type = "t5"
        mock_from_pretrained.return_value = config
        result = get_model_info("t5")
        assert result.num_layers == 6

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_hidden_size_from_hidden_size_attr(
        self, mock_from_pretrained: MagicMock
    ) -> None:
        """hidden_size attribute is the primary source."""
        mock_from_pretrained.return_value = make_mock_config(hidden_size=2048)
        result = get_model_info("m")
        assert result.hidden_size == 2048

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_hidden_size_falls_back_to_n_embd(
        self, mock_from_pretrained: MagicMock
    ) -> None:
        """n_embd is used when hidden_size is absent."""
        config = MagicMock(spec=[])
        config.n_embd = 768
        config.num_hidden_layers = 12
        config.vocab_size = 50257
        config.tie_word_embeddings = False
        config.model_type = "gpt2"
        mock_from_pretrained.return_value = config
        result = get_model_info("gpt2-small")
        assert result.hidden_size == 768

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_vocab_size_read_from_config(self, mock_from_pretrained: MagicMock) -> None:
        """vocab_size is taken directly from config.vocab_size."""
        mock_from_pretrained.return_value = make_mock_config(vocab_size=128256)
        result = get_model_info("m")
        assert result.vocab_size == 128256

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_tie_word_embeddings_true(self, mock_from_pretrained: MagicMock) -> None:
        """tie_word_embeddings=True is stored correctly."""
        mock_from_pretrained.return_value = make_mock_config(tie_word_embeddings=True)
        result = get_model_info("m")
        assert result.tie_word_embeddings is True

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_tie_word_embeddings_false(self, mock_from_pretrained: MagicMock) -> None:
        """tie_word_embeddings=False is stored correctly."""
        mock_from_pretrained.return_value = make_mock_config(tie_word_embeddings=False)
        result = get_model_info("m")
        assert result.tie_word_embeddings is False

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_tie_word_embeddings_defaults_to_true_when_absent(
        self, mock_from_pretrained: MagicMock
    ) -> None:
        """tie_word_embeddings defaults to True when the attribute is absent."""
        config = MagicMock(spec=[])
        config.num_hidden_layers = 4
        config.hidden_size = 64
        config.vocab_size = 1000
        config.model_type = "unknown-arch"
        # tie_word_embeddings NOT set - getattr should return the default True
        mock_from_pretrained.return_value = config
        result = get_model_info("m")
        assert result.tie_word_embeddings is True

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_model_type_stored(self, mock_from_pretrained: MagicMock) -> None:
        """model_type from config is stored in ModelInfo."""
        mock_from_pretrained.return_value = make_mock_config(model_type="mistral")
        result = get_model_info("m")
        assert result.model_type == "mistral"

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_model_type_defaults_to_unknown_when_absent(
        self, mock_from_pretrained: MagicMock
    ) -> None:
        """model_type defaults to 'unknown' when absent from config."""
        config = MagicMock(spec=[])
        config.num_hidden_layers = 4
        config.hidden_size = 64
        config.vocab_size = 1000
        config.tie_word_embeddings = True
        mock_from_pretrained.return_value = config
        result = get_model_info("m")
        assert result.model_type == "unknown"

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_custom_revision_forwarded(self, mock_from_pretrained: MagicMock) -> None:
        """A custom revision string is forwarded to AutoConfig."""
        mock_from_pretrained.return_value = make_mock_config()
        get_model_info("org/model", revision="abc123")
        mock_from_pretrained.assert_called_once_with("org/model", revision="abc123")

    @patch("think_deep.model.info.AutoConfig.from_pretrained")
    def test_full_typical_llama_config(self, mock_from_pretrained: MagicMock) -> None:
        """End-to-end: typical Llama config returns expected ModelInfo."""
        mock_from_pretrained.return_value = make_mock_config(
            num_hidden_layers=32,
            hidden_size=4096,
            vocab_size=32000,
            tie_word_embeddings=False,
            model_type="llama",
        )
        result = get_model_info("meta-llama/Llama-2-7b-hf")
        assert result == ModelInfo(
            model_id="meta-llama/Llama-2-7b-hf",
            num_layers=32,
            hidden_size=4096,
            vocab_size=32000,
            tie_word_embeddings=False,
            model_type="llama",
        )
