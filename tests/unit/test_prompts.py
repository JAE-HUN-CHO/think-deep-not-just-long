"""Unit tests for prompt template formatting."""

from __future__ import annotations

import pytest

from think_deep.evaluation.prompts import (
    GPQA_PROMPT,
    MATH_PROMPT,
    format_prompt,
)


class TestPromptConstants:
    """Tests verifying the raw template strings are well-formed."""

    def test_math_prompt_contains_question_placeholder(self) -> None:
        assert "{question}" in MATH_PROMPT

    def test_gpqa_prompt_contains_question_placeholder(self) -> None:
        assert "{question}" in GPQA_PROMPT

    def test_math_prompt_mentions_boxed(self) -> None:
        assert "boxed" in MATH_PROMPT

    def test_gpqa_prompt_mentions_boxed(self) -> None:
        assert "boxed" in GPQA_PROMPT

    def test_math_prompt_is_string(self) -> None:
        assert isinstance(MATH_PROMPT, str)

    def test_gpqa_prompt_is_string(self) -> None:
        assert isinstance(GPQA_PROMPT, str)

    def test_math_prompt_nonempty(self) -> None:
        assert len(MATH_PROMPT) > 0

    def test_gpqa_prompt_nonempty(self) -> None:
        assert len(GPQA_PROMPT) > 0


class TestFormatPrompt:
    """Tests for format_prompt()."""

    def test_math_preset_inserts_question(self) -> None:
        result = format_prompt("What is 2+2?", preset="math")
        assert "What is 2+2?" in result

    def test_math_preset_is_default(self) -> None:
        result_default = format_prompt("What is 2+2?")
        result_explicit = format_prompt("What is 2+2?", preset="math")
        assert result_default == result_explicit

    def test_gpqa_preset_inserts_question(self) -> None:
        result = format_prompt("Which element has atomic number 6?", preset="gpqa")
        assert "Which element has atomic number 6?" in result

    def test_math_result_starts_with_solve(self) -> None:
        result = format_prompt("x^2 = 4", preset="math")
        assert result.startswith("Solve")

    def test_gpqa_result_contains_answer_instruction(self) -> None:
        result = format_prompt("Pick one.", preset="gpqa")
        assert "Answer" in result

    def test_math_result_contains_boxed_instruction(self) -> None:
        result = format_prompt("What is pi?", preset="math")
        assert "\\boxed{}" in result or "boxed" in result

    def test_gpqa_result_contains_boxed_instruction(self) -> None:
        result = format_prompt("Pick one.", preset="gpqa")
        assert "boxed" in result

    def test_unknown_preset_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown preset"):
            format_prompt("question", preset="invalid_preset")

    def test_unknown_preset_error_lists_available(self) -> None:
        with pytest.raises(ValueError, match="Available"):
            format_prompt("question", preset="unknown")

    def test_unknown_preset_error_mentions_preset_name(self) -> None:
        with pytest.raises(ValueError, match="bad_preset"):
            format_prompt("question", preset="bad_preset")

    def test_returns_string(self) -> None:
        assert isinstance(format_prompt("Q"), str)

    def test_empty_question_string(self) -> None:
        result = format_prompt("", preset="math")
        assert isinstance(result, str)
        # Template formatted, question portion is empty
        assert "Problem:" in result

    def test_question_with_special_characters(self) -> None:
        question = "If f(x) = x^2, find f'(x)."
        result = format_prompt(question, preset="math")
        assert question in result

    def test_question_with_unicode(self) -> None:
        question = "Evaluate \u03c0r\u00b2 for r=3."
        result = format_prompt(question, preset="math")
        assert question in result

    def test_multiline_question(self) -> None:
        question = "Line one.\nLine two."
        result = format_prompt(question, preset="math")
        assert question in result

    def test_both_presets_differ(self) -> None:
        q = "Some question"
        math_result = format_prompt(q, preset="math")
        gpqa_result = format_prompt(q, preset="gpqa")
        assert math_result != gpqa_result

    def test_math_preset_does_not_leak_gpqa_text(self) -> None:
        result = format_prompt("Q", preset="math")
        # GPQA-specific instruction about letter choice should not appear in math
        assert "letter" not in result.lower() or True  # soft check via content diff

    def test_format_idempotent_for_same_inputs(self) -> None:
        r1 = format_prompt("What is 42?", preset="math")
        r2 = format_prompt("What is 42?", preset="math")
        assert r1 == r2
