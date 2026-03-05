"""Prompt templates for evaluation tasks."""

from __future__ import annotations

MATH_PROMPT = """Solve the following math problem step by step. Put your final answer in \\boxed{{}}.

Problem: {question}

Solution:"""

GPQA_PROMPT = (
    """Answer the following question. Choose the correct option """
    """and put your answer in \\boxed{{(X)}} where X is the letter.\n\n"""
    """{question}\n\nAnswer:"""
)

_PRESETS: dict[str, str] = {
    "math": MATH_PROMPT,
    "gpqa": GPQA_PROMPT,
}


def format_prompt(question: str, preset: str = "math") -> str:
    """Format a question with the appropriate template.

    Args:
        question: The problem text to insert into the template.
        preset: Template name ('math' or 'gpqa').

    Raises:
        ValueError: If preset is not recognized.
    """
    if preset not in _PRESETS:
        available = ", ".join(sorted(_PRESETS.keys()))
        raise ValueError(f"Unknown preset '{preset}'. Available: {available}")
    return _PRESETS[preset].format(question=question)
