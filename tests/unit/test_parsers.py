"""Unit tests for answer parsing and comparison."""

from __future__ import annotations

from think_deep.evaluation.parsers import (
    answers_equal,
    normalize_answer,
    parse_answer,
    parse_answer_fallback,
    parse_boxed_answer,
)


class TestParseBoxedAnswer:
    """Tests for \\boxed{...} extraction."""

    def test_parse_boxed_numeric(self) -> None:
        assert parse_boxed_answer(r"The answer is \boxed{42}") == "42"

    def test_parse_boxed_fraction(self) -> None:
        assert parse_boxed_answer(r"We get \boxed{\frac{3}{4}}") == r"\frac{3}{4}"

    def test_parse_boxed_negative(self) -> None:
        assert parse_boxed_answer(r"Therefore \boxed{-7}") == "-7"

    def test_parse_boxed_multiple_choice(self) -> None:
        assert parse_boxed_answer(r"\boxed{(B)}") == "(B)"

    def test_parse_boxed_letter(self) -> None:
        assert parse_boxed_answer(r"\boxed{C}") == "C"

    def test_parse_no_boxed_returns_none(self) -> None:
        assert parse_boxed_answer("No boxed answer here") is None

    def test_parse_multiple_boxed_takes_last(self) -> None:
        text = r"First \boxed{1} then \boxed{2}"
        assert parse_boxed_answer(text) == "2"

    def test_parse_empty_string(self) -> None:
        assert parse_boxed_answer("") is None

    def test_parse_nested_braces(self) -> None:
        text = r"\boxed{\frac{1}{2} + \frac{1}{3}}"
        result = parse_boxed_answer(text)
        assert result == r"\frac{1}{2} + \frac{1}{3}"


class TestParseAnswerFallback:
    """Tests for fallback answer extraction."""

    def test_fallback_the_answer_is(self) -> None:
        assert parse_answer_fallback("The answer is 42") == "42"

    def test_fallback_no_answer(self) -> None:
        assert parse_answer_fallback("I don't know") is None

    def test_fallback_final_number(self) -> None:
        assert parse_answer_fallback("After calculation we get 99.5") == "99.5"


class TestParseAnswer:
    """Tests for combined parse_answer (boxed then fallback)."""

    def test_prefers_boxed(self) -> None:
        text = r"The answer is 10. So \boxed{42}"
        assert parse_answer(text) == "42"

    def test_falls_back_when_no_boxed(self) -> None:
        assert parse_answer("The answer is 42") == "42"

    def test_empty_string(self) -> None:
        assert parse_answer("") is None

    def test_no_answer(self) -> None:
        assert parse_answer("I don't know") is None


class TestNormalizeAnswer:
    """Tests for answer normalization."""

    def test_strip_whitespace(self) -> None:
        assert normalize_answer("  42  ") == "42"

    def test_fraction_to_decimal(self) -> None:
        assert normalize_answer(r"\frac{3}{4}") == "0.75"

    def test_remove_parens_from_mc(self) -> None:
        assert normalize_answer("(B)") == "B"

    def test_plain_number_unchanged(self) -> None:
        assert normalize_answer("42") == "42"


class TestAnswersEqual:
    """Tests for answer comparison with normalization."""

    def test_numeric_equal_integer_match(self) -> None:
        assert answers_equal("42", "42.0") is True

    def test_numeric_equal_fraction(self) -> None:
        assert answers_equal("3/4", "0.75") is True

    def test_mc_equal_case_insensitive(self) -> None:
        assert answers_equal("b", "B") is True

    def test_not_equal(self) -> None:
        assert answers_equal("42", "43") is False

    def test_latex_fraction_vs_decimal(self) -> None:
        assert answers_equal(r"\frac{3}{4}", "0.75") is True

    def test_exact_string_match(self) -> None:
        assert answers_equal("hello", "hello") is True

    def test_different_strings(self) -> None:
        assert answers_equal("hello", "world") is False
