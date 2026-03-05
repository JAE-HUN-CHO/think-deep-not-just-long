"""Unit tests for EvalReport and JSON/CSV export functions."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import pytest

from think_deep.evaluation.reporter import EvalReport, save_report_csv, save_report_json


def _make_report(
    model_id: str = "test-model",
    dataset: str = "math500",
    preset: str = "math",
    n_problems: int = 100,
    accuracy: float = 0.85,
    correlations: dict[str, tuple[float, float]] | None = None,
    binned_results: dict[str, dict[str, object]] | None = None,
) -> EvalReport:
    if correlations is None:
        correlations = {"dtr": (0.42, 0.001)}
    if binned_results is None:
        binned_results = {
            "dtr": {
                "bin_edges": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "bin_accuracies": [0.5, 0.6, 0.7, 0.8, 0.9],
                "bin_counts": [20, 20, 20, 20, 20],
            }
        }
    return EvalReport(
        model_id=model_id,
        dataset=dataset,
        preset=preset,
        n_problems=n_problems,
        accuracy=accuracy,
        correlations=correlations,
        binned_results=binned_results,
    )


class TestEvalReportDataclass:
    """Tests for the EvalReport dataclass."""

    def test_fields_accessible(self) -> None:
        report = _make_report()
        assert report.model_id == "test-model"
        assert report.dataset == "math500"
        assert report.preset == "math"
        assert report.n_problems == 100
        assert report.accuracy == pytest.approx(0.85)

    def test_correlations_stored(self) -> None:
        report = _make_report(correlations={"dtr": (0.42, 0.001)})
        assert "dtr" in report.correlations
        r, p = report.correlations["dtr"]
        assert r == pytest.approx(0.42)
        assert p == pytest.approx(0.001)

    def test_binned_results_stored(self) -> None:
        br = {
            "dtr": {
                "bin_edges": [0.0, 0.5, 1.0],
                "bin_accuracies": [0.6, 0.9],
                "bin_counts": [50, 50],
            }
        }
        report = _make_report(binned_results=br)
        assert "dtr" in report.binned_results

    def test_frozen_immutable(self) -> None:
        report = _make_report()
        with pytest.raises((AttributeError, TypeError)):
            report.accuracy = 0.0  # type: ignore[misc]

    def test_empty_correlations(self) -> None:
        report = _make_report(correlations={})
        assert report.correlations == {}

    def test_multiple_correlations(self) -> None:
        corr = {"dtr": (0.42, 0.001), "tokens": (0.15, 0.3)}
        report = _make_report(correlations=corr)
        assert len(report.correlations) == 2


class TestSaveReportJson:
    """Tests for save_report_json()."""

    def test_creates_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(), str(path))
            assert path.exists()

    def test_output_is_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    def test_model_id_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(model_id="gpt-4"), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert data["model_id"] == "gpt-4"

    def test_dataset_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(dataset="gpqa_diamond"), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert data["dataset"] == "gpqa_diamond"

    def test_preset_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(preset="gpqa"), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert data["preset"] == "gpqa"

    def test_n_problems_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(n_problems=250), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert data["n_problems"] == 250

    def test_accuracy_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(accuracy=0.73), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert data["accuracy"] == pytest.approx(0.73)

    def test_correlations_structure_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(
                _make_report(correlations={"dtr": (0.42, 0.001)}), str(path)
            )
            data = json.loads(path.read_text(encoding="utf-8"))
        assert "correlations" in data
        assert "dtr" in data["correlations"]
        assert data["correlations"]["dtr"]["r"] == pytest.approx(0.42)
        assert data["correlations"]["dtr"]["p_value"] == pytest.approx(0.001)

    def test_multiple_correlations_in_json(self) -> None:
        corr = {"dtr": (0.42, 0.001), "tokens": (0.15, 0.3)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(correlations=corr), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert "dtr" in data["correlations"]
        assert "tokens" in data["correlations"]

    def test_empty_correlations_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(correlations={}), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert data["correlations"] == {}

    def test_binned_results_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert "binned_results" in data
        assert "dtr" in data["binned_results"]

    def test_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "reports" / "report.json"
            save_report_json(_make_report(), str(path))
            assert path.exists()

    def test_json_is_indented(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(), str(path))
            content = path.read_text(encoding="utf-8")
        # Indented JSON has newlines inside
        assert "\n" in content

    def test_overwrites_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(model_id="first"), str(path))
            save_report_json(_make_report(model_id="second"), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert data["model_id"] == "second"

    def test_unicode_model_id_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_report_json(_make_report(model_id="model-\u00e9"), str(path))
            data = json.loads(path.read_text(encoding="utf-8"))
        assert data["model_id"] == "model-\u00e9"


class TestSaveReportCsv:
    """Tests for save_report_csv()."""

    def _read_csv_as_dict(self, path: Path) -> dict[str, str]:
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            rows = list(reader)
        # First row is header ["field", "value"]
        return {row[0]: row[1] for row in rows[1:]}

    def test_creates_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(), str(path))
            assert path.exists()

    def test_header_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(), str(path))
            with path.open(encoding="utf-8", newline="") as f:
                first_row = next(csv.reader(f))
        assert first_row == ["field", "value"]

    def test_model_id_in_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(model_id="gpt-4"), str(path))
            fields = self._read_csv_as_dict(path)
        assert fields["model_id"] == "gpt-4"

    def test_dataset_in_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(dataset="gpqa_diamond"), str(path))
            fields = self._read_csv_as_dict(path)
        assert fields["dataset"] == "gpqa_diamond"

    def test_preset_in_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(preset="gpqa"), str(path))
            fields = self._read_csv_as_dict(path)
        assert fields["preset"] == "gpqa"

    def test_n_problems_in_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(n_problems=250), str(path))
            fields = self._read_csv_as_dict(path)
        assert fields["n_problems"] == "250"

    def test_accuracy_formatted_four_decimals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(accuracy=0.85), str(path))
            fields = self._read_csv_as_dict(path)
        assert fields["accuracy"] == "0.8500"

    def test_correlation_r_in_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(
                _make_report(correlations={"dtr": (0.42, 0.001)}), str(path)
            )
            fields = self._read_csv_as_dict(path)
        assert "correlation_dtr_r" in fields
        assert fields["correlation_dtr_r"] == "0.4200"

    def test_correlation_p_in_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(
                _make_report(correlations={"dtr": (0.42, 0.001)}), str(path)
            )
            fields = self._read_csv_as_dict(path)
        assert "correlation_dtr_p" in fields
        assert fields["correlation_dtr_p"] == "0.001000"

    def test_multiple_correlations_all_in_csv(self) -> None:
        corr = {"dtr": (0.42, 0.001), "tokens": (0.15, 0.3)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(correlations=corr), str(path))
            fields = self._read_csv_as_dict(path)
        assert "correlation_dtr_r" in fields
        assert "correlation_tokens_r" in fields

    def test_no_correlations_csv_has_base_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(correlations={}), str(path))
            fields = self._read_csv_as_dict(path)
        assert "model_id" in fields
        assert "accuracy" in fields

    def test_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "reports" / "report.csv"
            save_report_csv(_make_report(), str(path))
            assert path.exists()

    def test_csv_is_parseable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(), str(path))
            with path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
        # Each row should have exactly 2 columns
        for row in rows:
            assert len(row) == 2

    def test_overwrites_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(model_id="first"), str(path))
            save_report_csv(_make_report(model_id="second"), str(path))
            fields = self._read_csv_as_dict(path)
        assert fields["model_id"] == "second"

    def test_accuracy_zero_formatted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(accuracy=0.0), str(path))
            fields = self._read_csv_as_dict(path)
        assert fields["accuracy"] == "0.0000"

    def test_accuracy_one_formatted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            save_report_csv(_make_report(accuracy=1.0), str(path))
            fields = self._read_csv_as_dict(path)
        assert fields["accuracy"] == "1.0000"
