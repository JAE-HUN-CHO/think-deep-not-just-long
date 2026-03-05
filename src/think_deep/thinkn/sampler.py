"""N-candidate generation orchestration."""

from __future__ import annotations

from dataclasses import dataclass

from think_deep.serving.base import GenerationResult, ServingBackend


@dataclass(frozen=True)
class Candidate:
    """Immutable candidate response from Think@n generation."""

    index: int
    text: str
    token_ids: list[int]
    num_tokens: int
    generation_result: GenerationResult


def generate_candidates(
    backend: ServingBackend,
    prompt: str,
    n: int,
    *,
    max_tokens: int = 512,
    temperature: float = 0.6,
    top_p: float = 0.95,
    seed: int | None = None,
) -> list[Candidate]:
    """Generate n candidate responses sequentially.

    Each candidate uses a different seed (seed + i) for diversity.
    If seed is None, no seed is passed to the backend.

    Args:
        backend: serving backend to generate with
        prompt: input prompt
        n: number of candidates to generate
        max_tokens: maximum tokens per candidate
        temperature: sampling temperature
        top_p: nucleus sampling parameter
        seed: base seed for reproducibility (each candidate gets seed + i)

    Returns:
        List of n Candidate objects.
    """
    candidates: list[Candidate] = []
    for i in range(n):
        candidate_seed = (seed + i) if seed is not None else None
        result = backend.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=candidate_seed,
        )
        candidates.append(
            Candidate(
                index=i,
                text=result.text,
                token_ids=result.token_ids,
                num_tokens=result.num_tokens,
                generation_result=result,
            )
        )
    return candidates
