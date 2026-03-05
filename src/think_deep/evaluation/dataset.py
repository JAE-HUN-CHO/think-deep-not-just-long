"""JSONL dataset loading and result saving for evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Problem:
    """Immutable representation of a single evaluation problem."""

    question: str
    expected_answer: str
    category: str = ""
    difficulty: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


def load_dataset(path: str) -> list[Problem]:
    """Load problems from JSONL file.

    Each line should be a JSON object with at least 'question' and 'answer' fields.
    Optional fields: 'category', 'difficulty', plus any extra metadata.
    """
    problems: list[Problem] = []
    file_path = Path(path)

    with file_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_num}: {e}") from e

            if "question" not in data or "answer" not in data:
                raise ValueError(
                    f"Line {line_num} missing required 'question' or 'answer' field"
                )

            # Extract known fields, put the rest in metadata
            known_keys = {"question", "answer", "category", "difficulty"}
            extra = {k: v for k, v in data.items() if k not in known_keys}

            problems.append(
                Problem(
                    question=data["question"],
                    expected_answer=data["answer"],
                    category=data.get("category", ""),
                    difficulty=data.get("difficulty", ""),
                    metadata=extra,
                )
            )

    return problems


def save_results(results: list[dict[str, object]], path: str) -> None:
    """Save evaluation results to JSONL file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
