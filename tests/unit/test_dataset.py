"""Unit tests for JSONL dataset loading and result saving."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from think_deep.evaluation.dataset import Problem, load_dataset, save_results


class TestProblemDataclass:
    """Tests for the Problem dataclass."""

    def test_required_fields(self) -> None:
        p = Problem(question="What is 2+2?", expected_answer="4")
        assert p.question == "What is 2+2?"
        assert p.expected_answer == "4"

    def test_default_category_is_empty(self) -> None:
        p = Problem(question="Q", expected_answer="A")
        assert p.category == ""

    def test_default_difficulty_is_empty(self) -> None:
        p = Problem(question="Q", expected_answer="A")
        assert p.difficulty == ""

    def test_default_metadata_is_empty_dict(self) -> None:
        p = Problem(question="Q", expected_answer="A")
        assert p.metadata == {}

    def test_optional_fields_set(self) -> None:
        p = Problem(
            question="Q",
            expected_answer="A",
            category="math",
            difficulty="hard",
            metadata={"source": "AMC"},
        )
        assert p.category == "math"
        assert p.difficulty == "hard"
        assert p.metadata == {"source": "AMC"}

    def test_frozen_immutable(self) -> None:
        p = Problem(question="Q", expected_answer="A")
        with pytest.raises((AttributeError, TypeError)):
            p.question = "changed"  # type: ignore[misc]

    def test_equality(self) -> None:
        p1 = Problem(question="Q", expected_answer="A", category="math")
        p2 = Problem(question="Q", expected_answer="A", category="math")
        assert p1 == p2

    def test_inequality(self) -> None:
        p1 = Problem(question="Q1", expected_answer="A")
        p2 = Problem(question="Q2", expected_answer="A")
        assert p1 != p2

    def test_metadata_default_not_shared_between_instances(self) -> None:
        p1 = Problem(question="Q", expected_answer="A")
        p2 = Problem(question="Q", expected_answer="A")
        # Each instance should have its own metadata dict
        assert p1.metadata is not p2.metadata


class TestLoadDataset:
    """Tests for load_dataset()."""

    def _write_jsonl(self, lines: list[dict], path: Path) -> None:
        with path.open("w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")

    def test_load_single_problem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl([{"question": "What is 2+2?", "answer": "4"}], path)
            problems = load_dataset(str(path))
        assert len(problems) == 1
        assert problems[0].question == "What is 2+2?"
        assert problems[0].expected_answer == "4"

    def test_load_multiple_problems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl(
                [
                    {"question": "Q1", "answer": "A1"},
                    {"question": "Q2", "answer": "A2"},
                    {"question": "Q3", "answer": "A3"},
                ],
                path,
            )
            problems = load_dataset(str(path))
        assert len(problems) == 3
        assert problems[1].question == "Q2"
        assert problems[2].expected_answer == "A3"

    def test_load_with_optional_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl(
                [
                    {
                        "question": "Solve x^2=4",
                        "answer": "2",
                        "category": "algebra",
                        "difficulty": "easy",
                    }
                ],
                path,
            )
            problems = load_dataset(str(path))
        assert problems[0].category == "algebra"
        assert problems[0].difficulty == "easy"

    def test_extra_fields_go_to_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl(
                [{"question": "Q", "answer": "A", "source": "AMC", "year": 2023}],
                path,
            )
            problems = load_dataset(str(path))
        assert problems[0].metadata["source"] == "AMC"
        assert problems[0].metadata["year"] == 2023

    def test_skips_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(
                '{"question": "Q1", "answer": "A1"}\n\n{"question": "Q2", "answer": "A2"}\n',
                encoding="utf-8",
            )
            problems = load_dataset(str(path))
        assert len(problems) == 2

    def test_missing_question_field_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl([{"answer": "A"}], path)
            with pytest.raises(ValueError, match="missing required"):
                load_dataset(str(path))

    def test_missing_answer_field_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl([{"question": "Q"}], path)
            with pytest.raises(ValueError, match="missing required"):
                load_dataset(str(path))

    def test_invalid_json_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("not valid json\n", encoding="utf-8")
            with pytest.raises(ValueError, match="Invalid JSON on line 1"):
                load_dataset(str(path))

    def test_invalid_json_reports_correct_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(
                '{"question": "Q", "answer": "A"}\nbad json here\n',
                encoding="utf-8",
            )
            with pytest.raises(ValueError, match="line 2"):
                load_dataset(str(path))

    def test_empty_file_returns_empty_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("", encoding="utf-8")
            problems = load_dataset(str(path))
        assert problems == []

    def test_only_blank_lines_returns_empty_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("\n\n\n", encoding="utf-8")
            problems = load_dataset(str(path))
        assert problems == []

    def test_returns_problem_instances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl([{"question": "Q", "answer": "A"}], path)
            problems = load_dataset(str(path))
        assert isinstance(problems[0], Problem)

    def test_metadata_excludes_known_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl(
                [
                    {
                        "question": "Q",
                        "answer": "A",
                        "category": "math",
                        "difficulty": "hard",
                        "extra": "value",
                    }
                ],
                path,
            )
            problems = load_dataset(str(path))
        meta = problems[0].metadata
        assert "question" not in meta
        assert "answer" not in meta
        assert "category" not in meta
        assert "difficulty" not in meta
        assert "extra" in meta

    def test_unicode_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            self._write_jsonl(
                [{"question": "Solve: \u03c0r\u00b2", "answer": "\u03c0"}], path
            )
            problems = load_dataset(str(path))
        assert "\u03c0" in problems[0].question
        assert problems[0].expected_answer == "\u03c0"


class TestSaveResults:
    """Tests for save_results()."""

    def test_saves_single_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            save_results([{"question": "Q", "correct": True}], str(path))
            lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["question"] == "Q"
        assert data["correct"] is True

    def test_saves_multiple_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            results = [{"id": 1}, {"id": 2}, {"id": 3}]
            save_results(results, str(path))
            lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 3
        assert json.loads(lines[2])["id"] == 3

    def test_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "deep" / "results.jsonl"
            save_results([{"x": 1}], str(path))
            assert path.exists()

    def test_saves_empty_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            save_results([], str(path))
            content = path.read_text(encoding="utf-8")
        assert content == ""

    def test_each_line_is_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            save_results([{"a": 1}, {"b": 2}], str(path))
            for line in path.read_text(encoding="utf-8").strip().split("\n"):
                data = json.loads(line)
                assert isinstance(data, dict)

    def test_unicode_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            save_results([{"answer": "\u03c0"}], str(path))
            data = json.loads(path.read_text(encoding="utf-8").strip())
        assert data["answer"] == "\u03c0"

    def test_overwrites_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            save_results([{"id": 1}], str(path))
            save_results([{"id": 99}], str(path))
            lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 1
        assert json.loads(lines[0])["id"] == 99
