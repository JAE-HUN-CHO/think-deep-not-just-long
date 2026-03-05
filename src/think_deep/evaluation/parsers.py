"""Answer extraction and comparison for evaluation pipeline."""

from __future__ import annotations

import re


def parse_boxed_answer(text: str) -> str | None:
    """Extract answer from \\boxed{...} in LaTeX output.

    Takes the LAST \\boxed{} if multiple present.
    Handles nested braces.
    Returns None if no boxed answer found.
    """
    if not text:
        return None

    results: list[str] = []
    pattern = r"\\boxed\{"
    for match in re.finditer(pattern, text):
        start = match.end()
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            results.append(text[start : pos - 1])

    if not results:
        return None
    return results[-1]


def parse_answer_fallback(text: str) -> str | None:
    """Fallback: look for 'the answer is X' or final number."""
    if not text:
        return None

    # Try "the answer is X" pattern (case-insensitive)
    answer_match = re.search(
        r"[Tt]he\s+answer\s+is\s+([^\s.,;]+(?:\.[0-9]+)?)",
        text,
    )
    if answer_match:
        return answer_match.group(1)

    # Try final number in text
    number_matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if number_matches:
        return number_matches[-1]

    return None


def parse_answer(text: str) -> str | None:
    """Try boxed first, then fallback."""
    if not text:
        return None

    boxed = parse_boxed_answer(text)
    if boxed is not None:
        return boxed

    return parse_answer_fallback(text)


def _try_parse_float(s: str) -> float | None:
    """Attempt to parse a string as a float. Returns None on failure."""
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def _try_parse_fraction(s: str) -> float | None:
    """Attempt to parse a fraction string (a/b or \\frac{a}{b}) as a float."""
    # LaTeX fraction: \frac{a}{b}
    latex_match = re.match(r"\\frac\{([^}]+)\}\{([^}]+)\}", s)
    if latex_match:
        num = _try_parse_float(latex_match.group(1))
        den = _try_parse_float(latex_match.group(2))
        if num is not None and den is not None and den != 0:
            return num / den
        return None

    # Plain fraction: a/b
    slash_match = re.match(r"^(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)$", s)
    if slash_match:
        num = _try_parse_float(slash_match.group(1))
        den = _try_parse_float(slash_match.group(2))
        if num is not None and den is not None and den != 0:
            return num / den
        return None

    return None


def normalize_answer(answer: str) -> str:
    """Normalize: strip whitespace, convert fractions, remove parens from MC.

    Returns a canonical string form suitable for comparison.
    """
    answer = answer.strip()

    # Try LaTeX fraction -> decimal
    frac_val = _try_parse_fraction(answer)
    if frac_val is not None:
        return str(frac_val)

    # Remove parentheses from multiple-choice answers like (B) -> B
    mc_match = re.match(r"^\(([A-Za-z])\)$", answer)
    if mc_match:
        return mc_match.group(1)

    return answer


def answers_equal(predicted: str, expected: str, tolerance: float = 1e-6) -> bool:
    """Compare answers with normalization.

    Handles: numeric equality (42 == 42.0), fraction equality (3/4 == 0.75),
    multiple-choice case-insensitive (b == B).
    """
    norm_pred = normalize_answer(predicted)
    norm_exp = normalize_answer(expected)

    # Exact string match (case-insensitive for letters)
    if norm_pred.lower() == norm_exp.lower():
        return True

    # Try numeric comparison
    pred_val = _try_parse_fraction(predicted) or _try_parse_float(norm_pred)
    exp_val = _try_parse_fraction(expected) or _try_parse_float(norm_exp)

    if pred_val is not None and exp_val is not None:
        return abs(pred_val - exp_val) < tolerance

    return False
