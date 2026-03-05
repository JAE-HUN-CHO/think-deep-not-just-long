"""Evaluation report generation in JSON and CSV formats."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalReport:
    """Immutable evaluation report."""

    model_id: str
    dataset: str
    preset: str
    n_problems: int
    accuracy: float
    correlations: dict[str, tuple[float, float]]  # metric_name -> (r, p_value)
    binned_results: dict[str, dict[str, object]]  # metric_name -> binned_accuracy result


def save_report_json(report: EvalReport, path: str) -> None:
    """Save evaluation report as JSON."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "model_id": report.model_id,
        "dataset": report.dataset,
        "preset": report.preset,
        "n_problems": report.n_problems,
        "accuracy": report.accuracy,
        "correlations": {
            name: {"r": r, "p_value": p}
            for name, (r, p) in report.correlations.items()
        },
        "binned_results": report.binned_results,
    }

    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_report_csv(report: EvalReport, path: str) -> None:
    """Save evaluation report summary as CSV."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["field", "value"])
        writer.writerow(["model_id", report.model_id])
        writer.writerow(["dataset", report.dataset])
        writer.writerow(["preset", report.preset])
        writer.writerow(["n_problems", report.n_problems])
        writer.writerow(["accuracy", f"{report.accuracy:.4f}"])

        for name, (r, p) in report.correlations.items():
            writer.writerow([f"correlation_{name}_r", f"{r:.4f}"])
            writer.writerow([f"correlation_{name}_p", f"{p:.6f}"])
