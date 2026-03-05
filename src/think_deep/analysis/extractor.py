"""Extract hidden states from all layers and project through LM head."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class TokenAnalysis:
    """Per-token analysis result across all layers."""

    token_id: int
    token_str: str
    position: int
    layer_logits: np.ndarray  # shape: (num_layers, vocab_size) - softmax probs per layer
    final_logits: np.ndarray  # shape: (vocab_size,) - final layer softmax probs


@dataclass(frozen=True)
class SequenceAnalysis:
    """Full sequence analysis result."""

    tokens: list[TokenAnalysis]
    model_id: str
    num_layers: int
    vocab_size: int
    input_text: str
    generated_text: str


def load_model_and_tokenizer(
    model_id: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load model with output_hidden_states=True and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    effective_dtype = dtype if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        output_hidden_states=True,
        dtype=effective_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    return model, tokenizer


def extract_hidden_states(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_text: str,
    generated_ids: list[int],
    device: str = "cpu",
) -> SequenceAnalysis:
    """Extract hidden states for generated tokens using teacher-forcing.

    For causal LM: position i's hidden state predicts token i+1.
    We feed prompt + generated[:-1] and extract hidden states at positions
    len(prompt)-1 onward, which predict generated tokens.

    Args:
        model: HF model with output_hidden_states=True.
        tokenizer: corresponding tokenizer.
        prompt_text: the input prompt string.
        generated_ids: list of generated token IDs.
        device: torch device string.

    Returns:
        SequenceAnalysis with per-token, per-layer softmax distributions.
    """
    # Tokenize prompt
    prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").squeeze().tolist()
    if isinstance(prompt_ids, int):
        prompt_ids = [prompt_ids]

    # Teacher-forced input: prompt + generated[:-1]
    # Hidden state at position len(prompt)-1+j predicts generated[j]
    input_ids = prompt_ids + generated_ids[:-1]
    input_tensor = torch.tensor([input_ids], device=device)

    with torch.no_grad():
        outputs = model(input_tensor)

    # outputs.hidden_states: tuple of (num_layers+1) tensors,
    # each of shape (1, seq_len, hidden_size).
    # Index 0 = embedding layer, 1..L = transformer layers.
    hidden_states = outputs.hidden_states
    num_layers = len(hidden_states) - 1  # exclude embedding layer

    # Get LM head for projection
    lm_head = model.lm_head

    # Extract analysis for each generated token
    token_analyses: list[TokenAnalysis] = []
    prompt_len = len(prompt_ids)

    for j, token_id in enumerate(generated_ids):
        pos = prompt_len - 1 + j  # position in input that predicts generated[j]

        # Collect hidden states from all transformer layers at this position
        layer_logits_list: list[np.ndarray] = []
        for layer_idx in range(1, num_layers + 1):  # skip embedding layer
            h = hidden_states[layer_idx][0, pos, :]  # (hidden_size,)
            logits = lm_head(h.unsqueeze(0)).squeeze(0)  # (vocab_size,)
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
            layer_logits_list.append(probs)

        layer_logits = np.stack(layer_logits_list)  # (num_layers, vocab_size)
        final_logits = layer_logits[-1]  # last layer probs

        token_analyses.append(
            TokenAnalysis(
                token_id=token_id,
                token_str=tokenizer.decode([token_id]),
                position=j,
                layer_logits=layer_logits,
                final_logits=final_logits,
            )
        )

    return SequenceAnalysis(
        tokens=token_analyses,
        model_id=model.config._name_or_path,
        num_layers=num_layers,
        vocab_size=model.config.vocab_size,
        input_text=prompt_text,
        generated_text=tokenizer.decode(generated_ids),
    )


def compute_layer_distances(
    analysis: SequenceAnalysis,
    distance_fn: Callable[[np.ndarray, np.ndarray], float],
) -> np.ndarray:
    """Compute per-token, per-layer distances to final layer.

    Args:
        analysis: result from extract_hidden_states.
        distance_fn: callable(p, q) -> float, e.g. jsd.

    Returns:
        Array of shape (num_tokens, num_layers) where
        result[t][l] = distance(layer_l_probs, final_layer_probs) for token t.
    """
    num_tokens = len(analysis.tokens)
    num_layers = analysis.num_layers
    distances = np.zeros((num_tokens, num_layers))

    for t, token in enumerate(analysis.tokens):
        final_probs = token.final_logits
        for layer in range(num_layers):
            distances[t, layer] = distance_fn(token.layer_logits[layer], final_probs)

    return distances
