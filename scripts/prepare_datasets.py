#!/usr/bin/env python3
"""Download and convert GPQA-Diamond dataset to JSONL format.

Usage:
    python scripts/prepare_datasets.py
    python scripts/prepare_datasets.py --verify
    python scripts/prepare_datasets.py --output data/gpqa_diamond.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def _parse_fingertap_row(row: dict) -> dict:
    """Parse a row from fingertap/GPQA-Diamond.

    Schema: question (text with choices), answer (letter A-D).
    Choices are embedded in question as 'A. ...', 'B. ...', etc.
    """
    import re

    full_text = row["question"]
    answer = row["answer"].strip().upper()

    # Extract choices: lines starting with A./B./C./D.
    choice_pattern = re.compile(r"^([A-D])\.\s*(.+)$", re.MULTILINE)
    matches = choice_pattern.findall(full_text)

    if len(matches) == 4:
        choices = [f"({letter}) {text.strip()}" for letter, text in matches]
    else:
        # Fallback: try a)/b)/c)/d) format
        choice_pattern2 = re.compile(r"^([a-d])\)\s*(.+)$", re.MULTILINE)
        matches2 = choice_pattern2.findall(full_text)
        if len(matches2) == 4:
            choices = [f"({letter.upper()}) {text.strip()}" for letter, text in matches2]
        else:
            choices = []

    return {
        "question": full_text,
        "choices": choices,
        "answer": answer,
        "category": "gpqa_diamond",
    }


def _parse_primary_row(row: dict, rng: random.Random) -> dict:
    """Parse a row from Idavidrein/gpqa (primary, gated source).

    Schema: Question, Correct Answer, Incorrect Answer 1/2/3.
    """
    question_text = row["Question"]
    correct = row["Correct Answer"]
    incorrect = [
        row["Incorrect Answer 1"],
        row["Incorrect Answer 2"],
        row["Incorrect Answer 3"],
    ]

    all_choices = [correct] + incorrect
    rng.shuffle(all_choices)

    correct_idx = all_choices.index(correct)
    answer_letter = chr(ord("A") + correct_idx)

    formatted_choices = [
        f"({chr(ord('A') + i)}) {choice}" for i, choice in enumerate(all_choices)
    ]
    full_question = question_text + "\n" + "\n".join(formatted_choices)

    return {
        "question": full_question,
        "choices": formatted_choices,
        "answer": answer_letter,
        "category": "gpqa_diamond",
    }


def download_gpqa_diamond(output_path: Path, seed: int = 42) -> int:
    """Download GPQA-Diamond from HuggingFace and convert to JSONL.

    Each line contains:
        {"question": "...", "choices": ["A...", ...], "answer": "B", "category": "gpqa_diamond"}

    The choices are shuffled per-question using the given seed for reproducibility.

    Returns:
        Number of problems written.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package required. Install with: pip install datasets", file=sys.stderr)
        sys.exit(1)

    print("Downloading GPQA-Diamond from HuggingFace...")

    # Try primary source (gated), then fallback (public, different schema)
    source = "primary"
    try:
        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    except Exception:
        print("Primary source unavailable (gated). Trying fingertap/GPQA-Diamond...")
        ds = load_dataset("fingertap/GPQA-Diamond", split="test")
        source = "fingertap"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for row in ds:
            if source == "fingertap":
                # fingertap schema: question (with choices embedded), answer (letter)
                record = _parse_fingertap_row(row)
            else:
                # Primary schema: Question, Correct Answer, Incorrect Answer 1/2/3
                record = _parse_primary_row(row, rng)

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} problems to {output_path}")
    return count


def verify_dataset(path: Path) -> bool:
    """Verify JSONL dataset integrity."""
    if not path.exists():
        print(f"ERROR: File not found: {path}", file=sys.stderr)
        return False

    required_keys = {"question", "choices", "answer", "category"}
    valid_answers = {"A", "B", "C", "D"}
    count = 0
    errors = 0

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  Line {line_num}: Invalid JSON: {e}")
                errors += 1
                continue

            missing = required_keys - set(data.keys())
            if missing:
                print(f"  Line {line_num}: Missing keys: {missing}")
                errors += 1
                continue

            if data["answer"] not in valid_answers:
                print(f"  Line {line_num}: Invalid answer '{data['answer']}', expected A-D")
                errors += 1

            if len(data["choices"]) != 4:
                print(f"  Line {line_num}: Expected 4 choices, got {len(data['choices'])}")
                errors += 1

            if not data["question"].strip():
                print(f"  Line {line_num}: Empty question")
                errors += 1

            count += 1

    if errors > 0:
        print(f"FAILED: {errors} errors in {count} problems")
        return False

    print(f"OK: {count} problems verified, 0 errors")
    if count != 198:
        print(f"  WARNING: Expected 198 problems (GPQA-Diamond), got {count}")

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GPQA-Diamond dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gpqa_diamond.jsonl"),
        help="Output JSONL path (default: data/gpqa_diamond.jsonl)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing dataset instead of downloading",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for choice shuffling (default: 42)",
    )
    args = parser.parse_args()

    if args.verify:
        ok = verify_dataset(args.output)
        sys.exit(0 if ok else 1)

    download_gpqa_diamond(args.output, seed=args.seed)
    print("\nVerifying...")
    ok = verify_dataset(args.output)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
