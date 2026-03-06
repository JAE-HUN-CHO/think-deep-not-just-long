#!/usr/bin/env python3
"""Generate experiment report from results.

Reads correlation and Think@n summaries, produces a markdown report
structured like the paper's Table 1 (correlation) and Table 2 (Think@n).

Usage:
    python scripts/generate_report.py \
      --input results/gpqa_diamond/ \
      --output docs/experiment_report.md

    python scripts/generate_report.py \
      --input results/smoke/ --verify
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


def load_json_safe(path: Path) -> dict | None:
    """Load JSON file, return None if not found."""
    if not path.exists():
        return None
    with path.open("r") as f:
        return json.load(f)


def generate_correlation_table(data: dict) -> str:
    """Generate Table 1: Correlation between metrics and accuracy."""
    lines = [
        "## Correlation Results (Table 1 Reproduction)",
        "",
        f"- **N questions**: {data['n_questions']}",
        f"- **N samples**: {data['n_samples']}",
        f"- **Overall accuracy**: {data['accuracy']:.4f}",
        "",
        "| Metric | Pearson r | p-value |",
        "|--------|-----------|---------|",
    ]

    # Order matching paper's Table 1
    metric_order = [
        ("token_count", "Token Count"),
        ("reverse_token_count", "Reverse Token Count"),
        ("avg_log_prob", "Log Probability"),
        ("neg_perplexity", "Neg Perplexity"),
        ("neg_entropy", "Neg Entropy"),
        ("self_certainty", "Self-Certainty"),
        ("dtr", "DTR"),
    ]

    correlations = data.get("correlations", {})
    for key, label in metric_order:
        if key in correlations:
            r = correlations[key]["pearson_r"]
            p = correlations[key]["p_value"]
            p_str = f"{p:.2e}" if p < 0.001 else f"{p:.4f}"
            lines.append(f"| {label} | {r:+.4f} | {p_str} |")
        else:
            lines.append(f"| {label} | - | - |")

    return "\n".join(lines)


def generate_thinkn_table(data: dict) -> str:
    """Generate Table 2: Think@n accuracy comparison."""
    lines = [
        "## Think@n Results (Table 2 Reproduction)",
        "",
        f"- **N questions**: {data['n_questions']}",
        f"- **N trials**: {data['n_trials']}",
        f"- **N evaluations**: {data['n_evaluations']}",
        "",
    ]

    if "avg_total_tokens" in data:
        lines.extend([
            f"- **Avg total tokens (all n)**: {data['avg_total_tokens']:.0f}",
            f"- **Avg Think@n cost tokens**: {data['avg_thinkn_cost_tokens']:.0f}",
            f"- **Cost reduction**: {data['cost_reduction_pct']:.1f}%",
            "",
        ])

    lines.extend([
        "| Method | Accuracy | Std |",
        "|--------|----------|-----|",
    ])

    # Order matching paper's Table 2
    method_order = [
        ("cons", "Cons@n"),
        ("mean", "Mean@n"),
        ("long", "Long@n"),
        ("short", "Short@n"),
        ("avg_log_prob", "Log Probability@n"),
        ("neg_perplexity", "Neg Perplexity@n"),
        ("neg_entropy", "Neg Entropy@n"),
        ("self_certainty", "Self-Certainty@n"),
        ("dtr", "Think@n (full)"),
        ("prefix_dtr", "Think@n (prefix)"),
    ]

    for key, label in method_order:
        acc_key = f"{key}_accuracy"
        std_key = f"{key}_std"
        if acc_key in data:
            acc = data[acc_key]
            std = data.get(std_key, 0.0)
            lines.append(f"| {label} | {acc:.4f} | {std:.4f} |")
        else:
            lines.append(f"| {label} | - | - |")

    return "\n".join(lines)


def generate_report(input_dir: Path) -> str:
    """Generate full markdown report."""
    sections = [
        "# Think Deep, Not Just Long - Experiment Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "---",
        "",
        "## 1. Experiment Setup",
        "",
        "### Paper Reference",
        "- **Title**: Think Deep, Not Just Long",
        "- **ArXiv**: 2602.13517",
        "",
        "### Verified Equations",
        "- JSD (Eq 2): natural log base e",
        "- Cumulative min (Eq 3): backward walk",
        "- Settling depth (Eq 4): 1-indexed layer number",
        "- Deep-thinking regime (Eq 5): ceil(rho * L) (corrected from pseudocode)",
        "- DTR (Eq 6): count(deep) / total",
        "- Log Probability (Eq 7)",
        "- Neg Perplexity (Eq 8)",
        "- Neg Entropy (Eq 9)",
        "- Self-Certainty (Eq 10)",
        "",
    ]

    # Correlation results
    corr_dir = input_dir / "correlation"
    corr_data = load_json_safe(corr_dir / "correlation_summary.json")
    if corr_data is None:
        # Try input_dir directly (for smoke tests)
        corr_data = load_json_safe(input_dir / "correlation_summary.json")

    if corr_data:
        sections.append(generate_correlation_table(corr_data))
        sections.append("")
    else:
        sections.extend(["## Correlation Results", "", "*No correlation data found.*", ""])

    # Think@n results
    thinkn_dir = input_dir / "thinkn"
    thinkn_data = load_json_safe(thinkn_dir / "thinkn_summary.json")
    if thinkn_data is None:
        thinkn_data = load_json_safe(input_dir / "thinkn_summary.json")

    if thinkn_data:
        sections.append(generate_thinkn_table(thinkn_data))
        sections.append("")
    else:
        sections.extend(["## Think@n Results", "", "*No Think@n data found.*", ""])

    # Per-question breakdown (if correlation data exists)
    if corr_data:
        sections.extend(_per_question_breakdown(input_dir, corr_data))

    sections.extend([
        "---",
        "",
        "## Analysis & Discussion",
        "",
        "*To be filled after experiment completion.*",
        "",
        "## Conclusion",
        "",
        "*To be filled after experiment completion.*",
    ])

    return "\n".join(sections)


def _per_question_breakdown(input_dir: Path, corr_data: dict) -> list[str]:
    """Generate per-question accuracy breakdown."""
    lines = [
        "",
        "## Per-Question Summary",
        "",
        "| Question | Accuracy | Avg DTR | Avg Tokens |",
        "|----------|----------|---------|------------|",
    ]

    corr_dir = input_dir / "correlation"
    if not corr_dir.exists():
        corr_dir = input_dir

    n_questions = corr_data.get("n_questions", 0)
    for q_idx in range(min(n_questions, 50)):  # cap at 50 rows
        checkpoint = load_json_safe(corr_dir / f"q_{q_idx:04d}.json")
        if checkpoint is None:
            continue

        samples = checkpoint.get("samples", [])
        if not samples:
            continue

        acc = sum(1 for s in samples if s["correct"]) / len(samples)
        avg_dtr = sum(s.get("dtr", 0) for s in samples) / len(samples)
        avg_tokens = sum(s.get("num_tokens", 0) for s in samples) / len(samples)

        q_text = checkpoint.get("question", "")[:60]
        lines.append(f"| Q{q_idx} | {acc:.2f} | {avg_dtr:.3f} | {avg_tokens:.0f} |")

    if n_questions > 50:
        lines.append(f"| ... | ({n_questions - 50} more) | | |")

    return lines


def verify_results(input_dir: Path) -> bool:
    """Verify result files exist and are valid."""
    ok = True

    # Check for any checkpoint files
    checkpoints = list(input_dir.rglob("q_*.json"))
    if not checkpoints:
        print(f"WARNING: No checkpoint files found in {input_dir}")
        ok = False
    else:
        print(f"OK: Found {len(checkpoints)} checkpoint files")

    # Check for summary files
    for name in ["correlation_summary.json", "thinkn_summary.json"]:
        for candidate in [input_dir / name, input_dir / "correlation" / name, input_dir / "thinkn" / name]:
            if candidate.exists():
                data = load_json_safe(candidate)
                if data:
                    print(f"OK: {candidate} ({len(data)} keys)")
                break
        else:
            print(f"INFO: {name} not found (may not have been generated yet)")

    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment report")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input results directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output markdown file (default: stdout)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify result files only",
    )
    args = parser.parse_args()

    if args.verify:
        ok = verify_results(args.input)
        sys.exit(0 if ok else 1)

    report = generate_report(args.input)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Report written to {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
