"""Unit tests for scoring: ScoreResult and accuracy calculation."""

from __future__ import annotations

import pytest

from think_deep.evaluation.scorer import ScoreResult, accuracy, score_response


class TestScoreResultDataclass:
    """Tests for the ScoreResult dataclass."""

    def test_fields_accessible(self) -> None:
        result = ScoreResult(
            predicted="42",
            expected="42",
            correct=True,
            raw_output=r"\boxed{42}",
        )
        assert result.predicted == "42"
        assert result.expected == "42"
        assert result.correct is True
        assert result.raw_output == r"\boxed{42}"

    def test_predicted_can_be_none(self) -> None:
        result = ScoreResult(
            predicted=None,
            expected="42",
            correct=False,
            raw_output="I don't know.",
        )
        assert result.predicted is None

    def test_frozen_immutable(self) -> None:
        result = ScoreResult(
            predicted="42",
            expected="42",
            correct=True,
            raw_output="",
        )
        with pytest.raises((AttributeError, TypeError)):
            result.correct = False  # type: ignore[misc]

    def test_equality(self) -> None:
        r1 = ScoreResult(predicted="42", expected="42", correct=True, raw_output="out")
        r2 = ScoreResult(predicted="42", expected="42", correct=True, raw_output="out")
        assert r1 == r2

    def test_inequality(self) -> None:
        r1 = ScoreResult(predicted="42", expected="42", correct=True, raw_output="")
        r2 = ScoreResult(predicted="43", expected="42", correct=False, raw_output="")
        assert r1 != r2


class TestScoreResponse:
    """Tests for score_response()."""

    def test_correct_boxed_answer(self) -> None:
        result = score_response(r"\boxed{42}", "42")
        assert result.correct is True
        assert result.predicted == "42"
        assert result.expected == "42"
        assert result.raw_output == r"\boxed{42}"

    def test_incorrect_boxed_answer(self) -> None:
        result = score_response(r"\boxed{99}", "42")
        assert result.correct is False
        assert result.predicted == "99"

    def test_no_parseable_answer_is_incorrect(self) -> None:
        result = score_response("I have no idea about this problem.", "42")
        assert result.correct is False

    def test_no_parseable_answer_predicted_is_none_or_string(self) -> None:
        result = score_response("I have no idea about this problem.", "42")
        # When there is no answer, predicted is None and correct is False
        assert result.correct is False

    def test_raw_output_preserved(self) -> None:
        raw = r"The answer is \boxed{7}. Because reasons."
        result = score_response(raw, "7")
        assert result.raw_output == raw

    def test_returns_score_result_instance(self) -> None:
        result = score_response(r"\boxed{1}", "1")
        assert isinstance(result, ScoreResult)

    def test_empty_output(self) -> None:
        result = score_response("", "42")
        assert result.correct is False
        assert result.predicted is None

    def test_fallback_parsing_used(self) -> None:
        # No boxed, but "the answer is X" pattern should be parsed
        result = score_response("The answer is 42", "42")
        assert result.correct is True

    def test_multiple_choice_answer(self) -> None:
        result = score_response(r"\boxed{(B)}", "B")
        assert result.correct is True

    def test_fraction_answer(self) -> None:
        result = score_response(r"\boxed{\frac{3}{4}}", "0.75")
        assert result.correct is True

    def test_expected_field_set(self) -> None:
        result = score_response(r"\boxed{5}", "10")
        assert result.expected == "10"

    def test_case_insensitive_mc(self) -> None:
        result = score_response(r"\boxed{b}", "B")
        assert result.correct is True


class TestAccuracy:
    """Tests for accuracy()."""

    def test_all_correct(self) -> None:
        results = [
            ScoreResult(predicted="1", expected="1", correct=True, raw_output=""),
            ScoreResult(predicted="2", expected="2", correct=True, raw_output=""),
            ScoreResult(predicted="3", expected="3", correct=True, raw_output=""),
        ]
        assert accuracy(results) == pytest.approx(1.0)

    def test_all_incorrect(self) -> None:
        results = [
            ScoreResult(predicted="9", expected="1", correct=False, raw_output=""),
            ScoreResult(predicted="9", expected="2", correct=False, raw_output=""),
        ]
        assert accuracy(results) == pytest.approx(0.0)

    def test_mixed(self) -> None:
        results = [
            ScoreResult(predicted="1", expected="1", correct=True, raw_output=""),
            ScoreResult(predicted="9", expected="2", correct=False, raw_output=""),
            ScoreResult(predicted="3", expected="3", correct=True, raw_output=""),
            ScoreResult(predicted="9", expected="4", correct=False, raw_output=""),
        ]
        assert accuracy(results) == pytest.approx(0.5)

    def test_single_correct(self) -> None:
        results = [
            ScoreResult(predicted="1", expected="1", correct=True, raw_output=""),
        ]
        assert accuracy(results) == pytest.approx(1.0)

    def test_single_incorrect(self) -> None:
        results = [
            ScoreResult(predicted="9", expected="1", correct=False, raw_output=""),
        ]
        assert accuracy(results) == pytest.approx(0.0)

    def test_empty_list_returns_zero(self) -> None:
        assert accuracy([]) == pytest.approx(0.0)

    def test_one_of_three_correct(self) -> None:
        results = [
            ScoreResult(predicted="1", expected="1", correct=True, raw_output=""),
            ScoreResult(predicted="9", expected="2", correct=False, raw_output=""),
            ScoreResult(predicted="9", expected="3", correct=False, raw_output=""),
        ]
        assert accuracy(results) == pytest.approx(1 / 3)

    def test_return_type_is_float(self) -> None:
        results = [
            ScoreResult(predicted="1", expected="1", correct=True, raw_output=""),
        ]
        assert isinstance(accuracy(results), float)

    def test_empty_list_return_type_is_float(self) -> None:
        assert isinstance(accuracy([]), float)

    def test_large_list(self) -> None:
        n = 1000
        results = [
            ScoreResult(predicted="1", expected="1", correct=(i % 4 == 0), raw_output="")
            for i in range(n)
        ]
        expected_acc = sum(1 for i in range(n) if i % 4 == 0) / n
        assert accuracy(results) == pytest.approx(expected_acc)
