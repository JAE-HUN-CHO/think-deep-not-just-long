"""Unit tests for CLI commands using typer CliRunner."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from think_deep.cli import _extract_sequences, app

runner = CliRunner()


class TestExtractSequences:
    def test_plain_tensor(self) -> None:
        import torch

        t = torch.tensor([[1, 2, 3]])
        result = _extract_sequences(t)
        assert torch.equal(result, t)

    def test_structured_output(self) -> None:
        import torch

        mock_output = MagicMock()
        mock_output.sequences = torch.tensor([[4, 5, 6]])
        result = _extract_sequences(mock_output)
        assert torch.equal(result, mock_output.sequences)


class TestDoctorCommand:
    def test_doctor_output(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "python" in result.stdout.lower()

    def test_doctor_shows_torch(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "torch" in result.stdout.lower()


class TestDownloadCommand:
    def test_download_success(self) -> None:
        with patch("think_deep.model.resolver.download_model", return_value="/fake/cache/path"):
            result = runner.invoke(app, ["download", "--model", "test/model", "--revision", "v1"])
        assert result.exit_code == 0
        assert "Cached at" in result.stdout
        assert "/fake/cache/path" in result.stdout


class TestAnalyzeCommand:
    def test_analyze_reads_json(self) -> None:
        report_data = {
            "model_id": "test-model",
            "dtr": 0.42,
            "num_deep_thinking": 5,
            "num_tokens": 20,
            "gamma": 0.5,
            "rho": 0.85,
            "tokens": [
                {"position": 0, "token_id": 1, "token_str": "hi",
                 "settling_depth": 3, "is_deep_thinking": True, "layer_distances": [0.1]},
                {"position": 1, "token_id": 2, "token_str": "there",
                 "settling_depth": 1, "is_deep_thinking": False, "layer_distances": [0.2]},
            ],
        }
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            json.dump(report_data, f)
            path = f.name

        try:
            result = runner.invoke(app, ["analyze", "--input", path])
            assert result.exit_code == 0
            assert "test-model" in result.stdout
            assert "0.42" in result.stdout
            assert "5" in result.stdout
            assert "0.5" in result.stdout
            assert "0.85" in result.stdout
            assert "2 tokens" in result.stdout
            assert "1 deep-thinking" in result.stdout
        finally:
            Path(path).unlink(missing_ok=True)

    def test_analyze_without_tokens(self) -> None:
        report_data = {
            "model_id": "minimal",
            "dtr": 0.1,
            "num_deep_thinking": 0,
            "num_tokens": 5,
            "gamma": 0.5,
            "rho": 0.85,
        }
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            json.dump(report_data, f)
            path = f.name

        try:
            result = runner.invoke(app, ["analyze", "--input", path])
            assert result.exit_code == 0
            assert "minimal" in result.stdout
        finally:
            Path(path).unlink(missing_ok=True)

    def test_analyze_missing_file(self) -> None:
        result = runner.invoke(app, ["analyze", "--input", "/nonexistent/file.json"])
        assert result.exit_code != 0


class TestMainHelp:
    def test_help_shows_commands(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "generate" in result.stdout
        assert "analyze" in result.stdout
        assert "doctor" in result.stdout
        assert "download" in result.stdout
        assert "thinkn" in result.stdout
        assert "evaluate" in result.stdout

    @pytest.mark.parametrize("cmd", ["generate", "analyze", "thinkn", "evaluate", "doctor", "download"])
    def test_subcommand_help(self, cmd: str) -> None:
        result = runner.invoke(app, [cmd, "--help"])
        assert result.exit_code == 0
        assert len(result.stdout) > 0
