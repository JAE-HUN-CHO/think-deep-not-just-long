"""Integration tests for hidden state extraction with tiny-gpt2."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from think_deep.analysis.extractor import (
    compute_layer_distances,
    extract_hidden_states,
    load_model_and_tokenizer,
)


@pytest.fixture(scope="module")
def tiny_model():
    """Load tiny-gpt2 for fast integration testing."""
    model, tokenizer = load_model_and_tokenizer(
        "sshleifer/tiny-gpt2",
        device="cpu",
        dtype=torch.float32,
    )
    return model, tokenizer


class TestExtractor:
    def test_extract_hidden_states_shape(self, tiny_model):
        """Hidden states should have correct shapes."""
        model, tokenizer = tiny_model
        prompt = "Hello"
        gen_ids = tokenizer.encode(" world", add_special_tokens=False)

        result = extract_hidden_states(model, tokenizer, prompt, gen_ids, device="cpu")

        assert len(result.tokens) == len(gen_ids)
        assert result.num_layers > 0
        for token in result.tokens:
            assert token.layer_logits.shape == (result.num_layers, result.vocab_size)
            assert token.final_logits.shape == (result.vocab_size,)

    def test_final_logits_are_probabilities(self, tiny_model):
        """Final logits should sum to ~1 (valid probability distribution)."""
        model, tokenizer = tiny_model
        prompt = "The"
        gen_ids = tokenizer.encode(" cat", add_special_tokens=False)

        result = extract_hidden_states(model, tokenizer, prompt, gen_ids, device="cpu")

        for token in result.tokens:
            np.testing.assert_allclose(token.final_logits.sum(), 1.0, atol=1e-5)

    def test_layer_distances_computable(self, tiny_model):
        """Should be able to compute distances from extraction result."""
        from think_deep.analysis.dtr import jsd

        model, tokenizer = tiny_model
        prompt = "Hello"
        gen_ids = tokenizer.encode(" world", add_special_tokens=False)

        result = extract_hidden_states(model, tokenizer, prompt, gen_ids, device="cpu")
        distances = compute_layer_distances(result, jsd)

        assert distances.shape == (len(gen_ids), result.num_layers)
        assert np.all(distances >= 0)
        assert np.all(distances <= np.log(2) + 1e-6)

    def test_token_alignment(self, tiny_model):
        """Token IDs in analysis should match the generated IDs."""
        model, tokenizer = tiny_model
        prompt = "Hello"
        gen_ids = tokenizer.encode(" world is", add_special_tokens=False)

        result = extract_hidden_states(model, tokenizer, prompt, gen_ids, device="cpu")

        for i, token in enumerate(result.tokens):
            assert token.token_id == gen_ids[i], f"Token mismatch at position {i}"
