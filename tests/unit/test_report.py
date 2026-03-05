"""Tests for analysis/report.py - TokenReport and SequenceReport dataclasses."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from think_deep.analysis.report import SequenceReport, TokenReport, save_report


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def make_token_report(
    position: int = 0,
    token_id: int = 42,
    token_str: str = "hello",
    settling_depth: int = 5,
    is_deep_thinking: bool = False,
    layer_distances: list[float] | None = None,
) -> TokenReport:
    if layer_distances is None:
        layer_distances = [0.1, 0.2, 0.3, 0.4, 0.5]
    return TokenReport(
        position=position,
        token_id=token_id,
        token_str=token_str,
        settling_depth=settling_depth,
        is_deep_thinking=is_deep_thinking,
        layer_distances=layer_distances,
    )


def make_sequence_report(
    tokens: list[TokenReport] | None = None,
    baselines: dict[str, float] | None = None,
) -> SequenceReport:
    if tokens is None:
        tokens = [make_token_report()]
    return SequenceReport(
        model_id="test/model",
        input_text="What is 2+2?",
        generated_text="4",
        num_layers=32,
        num_tokens=len(tokens),
        dtr=0.25,
        num_deep_thinking=1,
        gamma=0.5,
        rho=0.85,
        tokens=tokens,
        baselines=baselines if baselines is not None else {},
    )


# ---------------------------------------------------------------------------
# TokenReport tests
# ---------------------------------------------------------------------------


class TestTokenReport:
    """Tests for the TokenReport frozen dataclass."""

    def test_creation_with_all_fields(self) -> None:
        """TokenReport stores all fields correctly."""
        distances = [0.1, 0.2, 0.3]
        tr = TokenReport(
            position=3,
            token_id=999,
            token_str=" world",
            settling_depth=2,
            is_deep_thinking=True,
            layer_distances=distances,
        )
        assert tr.position == 3
        assert tr.token_id == 999
        assert tr.token_str == " world"
        assert tr.settling_depth == 2
        assert tr.is_deep_thinking is True
        assert tr.layer_distances == distances

    def test_is_frozen(self) -> None:
        """TokenReport is immutable - attribute assignment must raise."""
        tr = make_token_report()
        with pytest.raises((AttributeError, TypeError)):
            tr.position = 99  # type: ignore[misc]

    def test_equality(self) -> None:
        """Two TokenReports with identical fields are equal."""
        tr1 = make_token_report(position=1, token_id=10)
        tr2 = make_token_report(position=1, token_id=10)
        assert tr1 == tr2

    def test_inequality(self) -> None:
        """Different field values produce unequal TokenReports."""
        tr1 = make_token_report(position=0)
        tr2 = make_token_report(position=1)
        assert tr1 != tr2

    def test_empty_layer_distances(self) -> None:
        """TokenReport accepts an empty layer_distances list."""
        tr = make_token_report(layer_distances=[])
        assert tr.layer_distances == []

    def test_is_deep_thinking_false(self) -> None:
        """is_deep_thinking defaults to False in the helper and is stored."""
        tr = make_token_report(is_deep_thinking=False)
        assert tr.is_deep_thinking is False

    def test_is_deep_thinking_true(self) -> None:
        """is_deep_thinking=True is stored faithfully."""
        tr = make_token_report(is_deep_thinking=True)
        assert tr.is_deep_thinking is True

    def test_unicode_token_str(self) -> None:
        """token_str accepts unicode characters."""
        tr = make_token_report(token_str="\u00e9\u00e0\u00fc")
        assert tr.token_str == "\u00e9\u00e0\u00fc"


# ---------------------------------------------------------------------------
# SequenceReport construction tests
# ---------------------------------------------------------------------------


class TestSequenceReportConstruction:
    """Tests for SequenceReport creation and field access."""

    def test_creation_with_required_fields(self) -> None:
        """SequenceReport stores all required fields correctly."""
        tokens = [make_token_report(position=0), make_token_report(position=1)]
        report = SequenceReport(
            model_id="meta-llama/Llama-3-8B",
            input_text="Hello",
            generated_text="World",
            num_layers=32,
            num_tokens=2,
            dtr=0.5,
            num_deep_thinking=1,
            gamma=0.5,
            rho=0.85,
            tokens=tokens,
        )
        assert report.model_id == "meta-llama/Llama-3-8B"
        assert report.input_text == "Hello"
        assert report.generated_text == "World"
        assert report.num_layers == 32
        assert report.num_tokens == 2
        assert report.dtr == pytest.approx(0.5)
        assert report.num_deep_thinking == 1
        assert report.gamma == pytest.approx(0.5)
        assert report.rho == pytest.approx(0.85)
        assert len(report.tokens) == 2

    def test_baselines_defaults_to_empty_dict(self) -> None:
        """baselines field defaults to an empty dict when not supplied."""
        report = make_sequence_report()
        assert report.baselines == {}

    def test_baselines_custom_value(self) -> None:
        """baselines stores a custom dict correctly."""
        bl = {"uniform": 0.1, "random": 0.3}
        report = make_sequence_report(baselines=bl)
        assert report.baselines == bl

    def test_is_frozen(self) -> None:
        """SequenceReport is immutable."""
        report = make_sequence_report()
        with pytest.raises((AttributeError, TypeError)):
            report.dtr = 0.99  # type: ignore[misc]

    def test_empty_tokens_list(self) -> None:
        """SequenceReport accepts an empty tokens list."""
        report = make_sequence_report(tokens=[])
        assert report.tokens == []

    def test_multiple_tokens(self) -> None:
        """SequenceReport stores multiple TokenReport objects."""
        tokens = [make_token_report(position=i) for i in range(5)]
        report = make_sequence_report(tokens=tokens)
        assert len(report.tokens) == 5
        for i, tok in enumerate(report.tokens):
            assert tok.position == i


# ---------------------------------------------------------------------------
# SequenceReport.to_dict tests
# ---------------------------------------------------------------------------


class TestSequenceReportToDict:
    """Tests for SequenceReport.to_dict()."""

    def test_to_dict_top_level_keys(self) -> None:
        """to_dict returns a dict with all expected top-level keys."""
        report = make_sequence_report()
        d = report.to_dict()
        expected_keys = {
            "model_id",
            "input_text",
            "generated_text",
            "num_layers",
            "num_tokens",
            "dtr",
            "num_deep_thinking",
            "gamma",
            "rho",
            "baselines",
            "tokens",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_scalar_fields(self) -> None:
        """to_dict scalar fields match the report's attributes."""
        report = make_sequence_report()
        d = report.to_dict()
        assert d["model_id"] == report.model_id
        assert d["input_text"] == report.input_text
        assert d["generated_text"] == report.generated_text
        assert d["num_layers"] == report.num_layers
        assert d["num_tokens"] == report.num_tokens
        assert d["dtr"] == pytest.approx(report.dtr)
        assert d["num_deep_thinking"] == report.num_deep_thinking
        assert d["gamma"] == pytest.approx(report.gamma)
        assert d["rho"] == pytest.approx(report.rho)

    def test_to_dict_baselines(self) -> None:
        """to_dict includes baselines correctly."""
        bl = {"uniform": 0.12, "peaked": 0.88}
        report = make_sequence_report(baselines=bl)
        d = report.to_dict()
        assert d["baselines"] == bl

    def test_to_dict_tokens_structure(self) -> None:
        """to_dict serialises each token with the correct keys."""
        token = make_token_report(
            position=7,
            token_id=123,
            token_str=" cat",
            settling_depth=3,
            is_deep_thinking=True,
            layer_distances=[0.9, 0.5, 0.1],
        )
        report = make_sequence_report(tokens=[token])
        d = report.to_dict()
        assert len(d["tokens"]) == 1
        t = d["tokens"][0]
        assert t["position"] == 7
        assert t["token_id"] == 123
        assert t["token_str"] == " cat"
        assert t["settling_depth"] == 3
        assert t["is_deep_thinking"] is True
        assert t["layer_distances"] == [0.9, 0.5, 0.1]

    def test_to_dict_token_keys(self) -> None:
        """Each token dict has exactly the expected keys."""
        report = make_sequence_report()
        d = report.to_dict()
        expected_token_keys = {
            "position",
            "token_id",
            "token_str",
            "settling_depth",
            "is_deep_thinking",
            "layer_distances",
        }
        assert set(d["tokens"][0].keys()) == expected_token_keys

    def test_to_dict_empty_tokens(self) -> None:
        """to_dict with no tokens returns an empty list for 'tokens'."""
        report = make_sequence_report(tokens=[])
        d = report.to_dict()
        assert d["tokens"] == []

    def test_to_dict_multiple_tokens(self) -> None:
        """to_dict serialises all tokens in order."""
        tokens = [make_token_report(position=i, token_id=i * 10) for i in range(3)]
        report = make_sequence_report(tokens=tokens)
        d = report.to_dict()
        assert len(d["tokens"]) == 3
        for i, t in enumerate(d["tokens"]):
            assert t["position"] == i
            assert t["token_id"] == i * 10

    def test_to_dict_returns_new_dict(self) -> None:
        """to_dict returns a plain dict, not the same object on repeat calls."""
        report = make_sequence_report()
        d1 = report.to_dict()
        d2 = report.to_dict()
        assert d1 == d2
        assert d1 is not d2


# ---------------------------------------------------------------------------
# SequenceReport.to_json tests
# ---------------------------------------------------------------------------


class TestSequenceReportToJson:
    """Tests for SequenceReport.to_json()."""

    def test_to_json_returns_string(self) -> None:
        """to_json returns a str."""
        report = make_sequence_report()
        result = report.to_json()
        assert isinstance(result, str)

    def test_to_json_is_valid_json(self) -> None:
        """to_json output can be parsed as JSON without error."""
        report = make_sequence_report()
        parsed = json.loads(report.to_json())
        assert isinstance(parsed, dict)

    def test_to_json_round_trip_scalars(self) -> None:
        """Scalars survive a to_json -> json.loads round trip."""
        report = make_sequence_report()
        parsed = json.loads(report.to_json())
        assert parsed["model_id"] == report.model_id
        assert parsed["dtr"] == pytest.approx(report.dtr)
        assert parsed["num_layers"] == report.num_layers

    def test_to_json_round_trip_tokens(self) -> None:
        """Tokens survive a to_json -> json.loads round trip."""
        token = make_token_report(
            position=0,
            token_id=1,
            token_str="hi",
            settling_depth=4,
            is_deep_thinking=False,
            layer_distances=[0.2, 0.4],
        )
        report = make_sequence_report(tokens=[token])
        parsed = json.loads(report.to_json())
        assert len(parsed["tokens"]) == 1
        t = parsed["tokens"][0]
        assert t["position"] == 0
        assert t["token_id"] == 1
        assert t["token_str"] == "hi"
        assert t["settling_depth"] == 4
        assert t["is_deep_thinking"] is False
        assert t["layer_distances"] == [0.2, 0.4]

    def test_to_json_preserves_unicode(self) -> None:
        """to_json preserves non-ASCII characters (ensure_ascii=False)."""
        token = make_token_report(token_str="\u4e2d\u6587")
        report = make_sequence_report(tokens=[token])
        json_str = report.to_json()
        # The raw unicode should appear in the output, not escaped
        assert "\u4e2d\u6587" in json_str

    def test_to_json_is_pretty_printed(self) -> None:
        """to_json uses indent=2 (pretty-printed), so it contains newlines."""
        report = make_sequence_report()
        json_str = report.to_json()
        assert "\n" in json_str

    def test_to_json_matches_to_dict(self) -> None:
        """to_json is consistent with to_dict."""
        report = make_sequence_report()
        from_json = json.loads(report.to_json())
        from_dict = report.to_dict()
        assert from_json == from_dict


# ---------------------------------------------------------------------------
# save_report tests
# ---------------------------------------------------------------------------


class TestSaveReport:
    """Tests for the save_report() helper function."""

    def test_save_report_creates_file(self) -> None:
        """save_report writes a file at the given path."""
        report = make_sequence_report()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "report.json")
            save_report(report, path)
            assert Path(path).exists()

    def test_save_report_file_contains_valid_json(self) -> None:
        """The file written by save_report contains parseable JSON."""
        report = make_sequence_report()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "report.json")
            save_report(report, path)
            with open(path) as f:
                data = json.load(f)
            assert isinstance(data, dict)

    def test_save_report_content_matches_to_dict(self) -> None:
        """The JSON written by save_report matches to_dict output."""
        tokens = [
            make_token_report(position=0, is_deep_thinking=True),
            make_token_report(position=1, is_deep_thinking=False),
        ]
        report = make_sequence_report(tokens=tokens, baselines={"b": 0.5})
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "out.json")
            save_report(report, path)
            with open(path) as f:
                data = json.load(f)
        assert data == report.to_dict()

    def test_save_report_overwrites_existing_file(self) -> None:
        """save_report overwrites an existing file at the path."""
        report = make_sequence_report()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "report.json")
            # Write something first
            Path(path).write_text("old content")
            save_report(report, path)
            with open(path) as f:
                data = json.load(f)
            assert data["model_id"] == "test/model"
