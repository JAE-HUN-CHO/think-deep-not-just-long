"""Model metadata extraction: layers, lm_head, vocab size, tied weights."""

from __future__ import annotations

from dataclasses import dataclass

from transformers import AutoConfig


@dataclass(frozen=True)
class ModelInfo:
    """Immutable model metadata extracted from HuggingFace config."""

    model_id: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    tie_word_embeddings: bool
    model_type: str


def get_model_info(model_id: str, revision: str = "main") -> ModelInfo:
    """Extract model metadata from HuggingFace config without loading weights.

    Different model architectures use different attribute names for the
    same concepts, so we try several known aliases.
    """
    config = AutoConfig.from_pretrained(model_id, revision=revision)

    # Different model architectures use different attribute names
    num_layers = getattr(
        config,
        "num_hidden_layers",
        getattr(config, "n_layer", getattr(config, "num_layers", 0)),
    )

    hidden_size = getattr(
        config,
        "hidden_size",
        getattr(config, "n_embd", 0),
    )

    return ModelInfo(
        model_id=model_id,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=config.vocab_size,
        tie_word_embeddings=getattr(config, "tie_word_embeddings", True),
        model_type=getattr(config, "model_type", "unknown"),
    )
