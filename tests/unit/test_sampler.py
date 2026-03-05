"""Unit tests for Think@n N-candidate generation orchestration.

Tests use a mock ServingBackend to isolate the orchestration logic in
generate_candidates from any real model inference.
"""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest

from think_deep.serving.base import GenerationResult, ServingBackend
from think_deep.thinkn.sampler import Candidate, generate_candidates


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_generation_result(
    text: str = "answer",
    token_ids: list[int] | None = None,
    num_tokens: int = 10,
    finish_reason: str = "stop",
) -> GenerationResult:
    """Build a GenerationResult with sensible defaults."""
    return GenerationResult(
        text=text,
        token_ids=token_ids if token_ids is not None else list(range(num_tokens)),
        num_tokens=num_tokens,
        finish_reason=finish_reason,
    )


def _make_backend(results: list[GenerationResult] | None = None) -> MagicMock:
    """Return a mock ServingBackend whose generate() returns results in sequence."""
    backend = MagicMock(spec=ServingBackend)
    if results is not None:
        backend.generate.side_effect = results
    else:
        backend.generate.return_value = _make_generation_result()
    return backend


# ---------------------------------------------------------------------------
# Candidate dataclass
# ---------------------------------------------------------------------------


class TestCandidate:
    """Tests for the Candidate frozen dataclass."""

    def test_candidate_construction(self) -> None:
        """Candidate stores all fields correctly."""
        result = _make_generation_result(text="hello", num_tokens=5)
        c = Candidate(
            index=0,
            text="hello",
            token_ids=[1, 2, 3, 4, 5],
            num_tokens=5,
            generation_result=result,
        )
        assert c.index == 0
        assert c.text == "hello"
        assert c.token_ids == [1, 2, 3, 4, 5]
        assert c.num_tokens == 5
        assert c.generation_result is result

    def test_candidate_is_frozen(self) -> None:
        """Candidate must be immutable."""
        result = _make_generation_result()
        c = Candidate(index=0, text="x", token_ids=[1], num_tokens=1, generation_result=result)
        with pytest.raises(AttributeError):
            c.index = 99  # type: ignore[misc]

    def test_candidate_text_mutability_forbidden(self) -> None:
        """text field cannot be reassigned."""
        result = _make_generation_result()
        c = Candidate(index=0, text="x", token_ids=[1], num_tokens=1, generation_result=result)
        with pytest.raises(AttributeError):
            c.text = "y"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# generate_candidates — basic behaviour
# ---------------------------------------------------------------------------


class TestGenerateCandidatesBasic:
    """Core orchestration behaviour of generate_candidates."""

    def test_returns_n_candidates(self) -> None:
        """generate_candidates returns exactly n Candidate objects."""
        backend = _make_backend()
        result = generate_candidates(backend, "prompt", n=4)
        assert len(result) == 4

    def test_returns_empty_list_for_zero_n(self) -> None:
        """n=0 returns an empty list without calling backend.generate."""
        backend = _make_backend()
        result = generate_candidates(backend, "prompt", n=0)
        assert result == []
        backend.generate.assert_not_called()

    def test_single_candidate(self) -> None:
        """n=1 returns exactly one Candidate."""
        backend = _make_backend()
        result = generate_candidates(backend, "prompt", n=1)
        assert len(result) == 1
        assert isinstance(result[0], Candidate)

    def test_candidates_are_candidate_instances(self) -> None:
        """Every returned element is a Candidate instance."""
        backend = _make_backend()
        candidates = generate_candidates(backend, "prompt", n=3)
        for c in candidates:
            assert isinstance(c, Candidate)

    def test_candidate_indices_are_sequential(self) -> None:
        """Candidate.index values are 0, 1, …, n-1."""
        backend = _make_backend()
        candidates = generate_candidates(backend, "prompt", n=5)
        assert [c.index for c in candidates] == list(range(5))

    def test_candidate_fields_mirror_generation_result(self) -> None:
        """Candidate.text, token_ids, num_tokens match the GenerationResult."""
        gr = _make_generation_result(text="hello world", token_ids=[10, 20, 30], num_tokens=3)
        backend = _make_backend(results=[gr])
        candidates = generate_candidates(backend, "prompt", n=1)

        c = candidates[0]
        assert c.text == gr.text
        assert c.token_ids == gr.token_ids
        assert c.num_tokens == gr.num_tokens
        assert c.generation_result is gr

    def test_generation_result_stored_on_candidate(self) -> None:
        """Each Candidate holds the exact GenerationResult returned by backend."""
        results = [
            _make_generation_result(text=f"ans_{i}", num_tokens=i + 1) for i in range(3)
        ]
        backend = _make_backend(results=results)
        candidates = generate_candidates(backend, "prompt", n=3)

        for i, c in enumerate(candidates):
            assert c.generation_result is results[i]

    def test_prompt_forwarded_to_backend(self) -> None:
        """The exact prompt string is passed as the first positional arg to backend.generate."""
        backend = _make_backend()
        prompt = "What is the capital of France?"
        generate_candidates(backend, prompt, n=2)

        for c in backend.generate.call_args_list:
            assert c.args[0] == prompt


# ---------------------------------------------------------------------------
# generate_candidates — seeding logic
# ---------------------------------------------------------------------------


class TestGenerateCandidatesSeeding:
    """Tests for seed-based diversity across candidates."""

    def test_no_seed_passes_none_to_backend(self) -> None:
        """When seed=None, every backend.generate call receives seed=None."""
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=3, seed=None)

        for c in backend.generate.call_args_list:
            assert c.kwargs["seed"] is None

    def test_seed_increments_per_candidate(self) -> None:
        """With seed=10, candidates get seeds 10, 11, 12, …"""
        n = 4
        base_seed = 10
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=n, seed=base_seed)

        seeds_used = [c.kwargs["seed"] for c in backend.generate.call_args_list]
        assert seeds_used == [base_seed + i for i in range(n)]

    def test_seed_zero_increments_correctly(self) -> None:
        """seed=0 gives seeds 0, 1, 2 (not None)."""
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=3, seed=0)

        seeds_used = [c.kwargs["seed"] for c in backend.generate.call_args_list]
        assert seeds_used == [0, 1, 2]

    def test_seed_none_vs_provided_difference(self) -> None:
        """Calling without seed and with seed=None both pass seed=None per call."""
        backend1 = _make_backend()
        backend2 = _make_backend()

        generate_candidates(backend1, "prompt", n=2)
        generate_candidates(backend2, "prompt", n=2, seed=None)

        for c in backend1.generate.call_args_list:
            assert c.kwargs["seed"] is None
        for c in backend2.generate.call_args_list:
            assert c.kwargs["seed"] is None

    def test_large_seed(self) -> None:
        """seed=999_999 increments correctly without overflow issues."""
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=3, seed=999_999)

        seeds_used = [c.kwargs["seed"] for c in backend.generate.call_args_list]
        assert seeds_used == [999_999, 1_000_000, 1_000_001]


# ---------------------------------------------------------------------------
# generate_candidates — generation parameters
# ---------------------------------------------------------------------------


class TestGenerateCandidatesParameters:
    """Tests that generation parameters are forwarded correctly."""

    def test_default_parameters(self) -> None:
        """Default max_tokens=512, temperature=0.6, top_p=0.95 are used."""
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=1)

        call_kwargs = backend.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 512
        assert call_kwargs["temperature"] == pytest.approx(0.6)
        assert call_kwargs["top_p"] == pytest.approx(0.95)

    def test_custom_max_tokens(self) -> None:
        """Custom max_tokens is forwarded to every backend call."""
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=3, max_tokens=256)

        for c in backend.generate.call_args_list:
            assert c.kwargs["max_tokens"] == 256

    def test_custom_temperature(self) -> None:
        """Custom temperature is forwarded to every backend call."""
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=3, temperature=0.9)

        for c in backend.generate.call_args_list:
            assert c.kwargs["temperature"] == pytest.approx(0.9)

    def test_custom_top_p(self) -> None:
        """Custom top_p is forwarded to every backend call."""
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=3, top_p=0.8)

        for c in backend.generate.call_args_list:
            assert c.kwargs["top_p"] == pytest.approx(0.8)

    def test_all_custom_parameters(self) -> None:
        """All custom parameters are forwarded together."""
        backend = _make_backend()
        generate_candidates(
            backend,
            "prompt",
            n=2,
            max_tokens=128,
            temperature=1.0,
            top_p=0.7,
            seed=42,
        )

        for i, c in enumerate(backend.generate.call_args_list):
            assert c.kwargs["max_tokens"] == 128
            assert c.kwargs["temperature"] == pytest.approx(1.0)
            assert c.kwargs["top_p"] == pytest.approx(0.7)
            assert c.kwargs["seed"] == 42 + i

    def test_parameters_consistent_across_all_candidates(self) -> None:
        """All n calls share the same max_tokens, temperature, top_p."""
        n = 5
        backend = _make_backend()
        generate_candidates(backend, "p", n=n, max_tokens=64, temperature=0.7, top_p=0.9)

        for c in backend.generate.call_args_list:
            assert c.kwargs["max_tokens"] == 64
            assert c.kwargs["temperature"] == pytest.approx(0.7)
            assert c.kwargs["top_p"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# generate_candidates — call count and ordering
# ---------------------------------------------------------------------------


class TestGenerateCandidatesCallOrdering:
    """Tests for sequential call ordering and backend interaction count."""

    def test_backend_called_exactly_n_times(self) -> None:
        """backend.generate is called exactly n times."""
        for n in [1, 3, 7]:
            backend = _make_backend()
            generate_candidates(backend, "prompt", n=n)
            assert backend.generate.call_count == n

    def test_candidates_returned_in_order(self) -> None:
        """Candidates are returned in the order they were generated (index 0..n-1)."""
        results = [
            _make_generation_result(text=f"candidate_{i}") for i in range(5)
        ]
        backend = _make_backend(results=results)
        candidates = generate_candidates(backend, "prompt", n=5)

        for i, c in enumerate(candidates):
            assert c.index == i
            assert c.text == f"candidate_{i}"

    def test_backend_calls_are_sequential(self) -> None:
        """backend.generate is called once per candidate in sequence (no batching)."""
        call_order = []

        def track_calls(prompt, **kwargs):
            call_order.append(kwargs.get("seed"))
            return _make_generation_result()

        backend = MagicMock(spec=ServingBackend)
        backend.generate.side_effect = track_calls

        generate_candidates(backend, "prompt", n=4, seed=0)

        assert call_order == [0, 1, 2, 3]

    def test_n_equals_one_calls_generate_once(self) -> None:
        """n=1 calls backend.generate exactly once."""
        backend = _make_backend()
        generate_candidates(backend, "prompt", n=1)
        backend.generate.assert_called_once()


# ---------------------------------------------------------------------------
# generate_candidates — edge cases
# ---------------------------------------------------------------------------


class TestGenerateCandidatesEdgeCases:
    """Edge cases for generate_candidates."""

    def test_empty_prompt(self) -> None:
        """Empty string prompt is forwarded as-is."""
        backend = _make_backend()
        generate_candidates(backend, "", n=2)

        for c in backend.generate.call_args_list:
            assert c.args[0] == ""

    def test_long_prompt(self) -> None:
        """Very long prompt is forwarded without truncation."""
        long_prompt = "x" * 10_000
        backend = _make_backend()
        generate_candidates(backend, long_prompt, n=1)

        assert backend.generate.call_args.args[0] == long_prompt

    def test_different_results_per_candidate(self) -> None:
        """Each candidate gets its own independent GenerationResult."""
        results = [
            _make_generation_result(text=f"result_{i}", num_tokens=i + 1)
            for i in range(4)
        ]
        backend = _make_backend(results=results)
        candidates = generate_candidates(backend, "prompt", n=4)

        texts = [c.text for c in candidates]
        assert texts == ["result_0", "result_1", "result_2", "result_3"]

        token_counts = [c.num_tokens for c in candidates]
        assert token_counts == [1, 2, 3, 4]

    def test_generation_result_with_metadata(self) -> None:
        """GenerationResult with metadata is preserved in Candidate."""
        gr = GenerationResult(
            text="ans",
            token_ids=[1, 2],
            num_tokens=2,
            finish_reason="length",
            metadata={"model": "test-model", "logprob": -0.5},
        )
        backend = _make_backend(results=[gr])
        candidates = generate_candidates(backend, "prompt", n=1)

        assert candidates[0].generation_result.metadata == {"model": "test-model", "logprob": -0.5}
        assert candidates[0].generation_result.finish_reason == "length"

    def test_zero_token_response(self) -> None:
        """Backend returning 0 tokens is handled without errors."""
        gr = _make_generation_result(text="", token_ids=[], num_tokens=0)
        backend = _make_backend(results=[gr])
        candidates = generate_candidates(backend, "prompt", n=1)

        assert candidates[0].num_tokens == 0
        assert candidates[0].text == ""
        assert candidates[0].token_ids == []

    def test_return_type_is_list(self) -> None:
        """Return value is always a plain list."""
        backend = _make_backend()
        result = generate_candidates(backend, "prompt", n=3)
        assert isinstance(result, list)

    def test_large_n(self) -> None:
        """n=50 produces 50 candidates with correct indices."""
        backend = _make_backend()
        candidates = generate_candidates(backend, "prompt", n=50)
        assert len(candidates) == 50
        assert [c.index for c in candidates] == list(range(50))
        assert backend.generate.call_count == 50
