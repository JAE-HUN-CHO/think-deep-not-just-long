"""E2E smoke tests using tiny-gpt2 on CPU.

These tests exercise the full CLI pipeline end-to-end via subprocess,
verifying that commands produce expected output and exit codes.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


def _run_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    """Run the think-deep CLI as a subprocess."""
    return subprocess.run(
        [sys.executable, "-m", "think_deep.cli", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class TestDoctorCommand:
    def test_doctor_runs(self) -> None:
        """Doctor command should succeed and report environment info."""
        result = _run_cli("doctor")
        assert result.returncode == 0
        assert "python" in result.stdout.lower()

    def test_doctor_reports_torch(self) -> None:
        """Doctor should report torch availability."""
        result = _run_cli("doctor")
        assert result.returncode == 0
        assert "torch" in result.stdout.lower()


class TestCLIHelp:
    @pytest.mark.parametrize(
        "cmd",
        ["generate", "analyze", "thinkn", "evaluate", "doctor", "download"],
    )
    def test_subcommand_help(self, cmd: str) -> None:
        """All subcommands should show help text."""
        result = _run_cli(cmd, "--help")
        assert result.returncode == 0
        assert len(result.stdout) > 0

    def test_main_help(self) -> None:
        """Main command should show help with all subcommands listed."""
        result = _run_cli("--help")
        assert result.returncode == 0
        assert "generate" in result.stdout
        assert "analyze" in result.stdout
        assert "thinkn" in result.stdout


class TestGenerateCommand:
    def test_generate_smoke(self) -> None:
        """Generate with tiny-gpt2 should produce a valid JSON report."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            output_path = f.name

        try:
            result = _run_cli(
                "generate",
                "Hello world",
                "--profile",
                "smoke-cpu",
                "--output",
                output_path,
                timeout=120,
            )
            assert result.returncode == 0, f"stderr: {result.stderr}"

            # Verify output file exists and is valid JSON
            report_path = Path(output_path)
            assert report_path.exists()
            assert report_path.stat().st_size > 0

            with open(output_path) as f:
                report = json.load(f)

            # Verify report structure
            assert "dtr" in report
            assert "tokens" in report
            assert "model_id" in report
            assert "num_layers" in report
            assert "num_tokens" in report
            assert "gamma" in report
            assert "rho" in report
            assert "input_text" in report
            assert "generated_text" in report

            # Verify DTR is in valid range
            assert isinstance(report["dtr"], float)
            assert 0.0 <= report["dtr"] <= 1.0

            # Verify tokens were generated
            assert report["num_tokens"] > 0
            assert len(report["tokens"]) == report["num_tokens"]

            # Verify token structure
            token = report["tokens"][0]
            assert "position" in token
            assert "token_id" in token
            assert "token_str" in token
            assert "settling_depth" in token
            assert "is_deep_thinking" in token
            assert "layer_distances" in token

        finally:
            Path(output_path).unlink(missing_ok=True)

    def test_generate_invalid_profile(self) -> None:
        """Generate with invalid profile should fail gracefully."""
        result = _run_cli(
            "generate",
            "Hello",
            "--profile",
            "nonexistent-profile",
            "--output",
            "/tmp/should_not_exist.json",
            timeout=30,
        )
        assert result.returncode != 0


class TestAnalyzeCommand:
    def test_analyze_reads_report(self) -> None:
        """Analyze should read and display a previously saved report."""
        # Create a minimal report file
        report_data = {
            "model_id": "test-model",
            "dtr": 0.5,
            "num_deep_thinking": 3,
            "num_tokens": 10,
            "gamma": 0.5,
            "rho": 0.85,
            "tokens": [
                {
                    "position": 0, "token_id": 1, "token_str": "a",
                    "settling_depth": 3, "is_deep_thinking": True, "layer_distances": [0.1],
                },
            ],
        }

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            json.dump(report_data, f)
            input_path = f.name

        try:
            result = _run_cli("analyze", "--input", input_path, timeout=30)
            assert result.returncode == 0
            assert "test-model" in result.stdout
            assert "0.5" in result.stdout
        finally:
            Path(input_path).unlink(missing_ok=True)


class TestGenerateAnalyzeRoundtrip:
    def test_generate_then_analyze(self) -> None:
        """Generate a report, then analyze it -- full roundtrip."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            output_path = f.name

        try:
            # Step 1: Generate
            gen_result = _run_cli(
                "generate",
                "The meaning of life is",
                "--profile",
                "smoke-cpu",
                "--output",
                output_path,
                timeout=120,
            )
            assert gen_result.returncode == 0, f"generate stderr: {gen_result.stderr}"

            # Step 2: Analyze the generated report
            analyze_result = _run_cli(
                "analyze",
                "--input",
                output_path,
                timeout=30,
            )
            assert analyze_result.returncode == 0, f"analyze stderr: {analyze_result.stderr}"
            assert "sshleifer/tiny-gpt2" in analyze_result.stdout
        finally:
            Path(output_path).unlink(missing_ok=True)
