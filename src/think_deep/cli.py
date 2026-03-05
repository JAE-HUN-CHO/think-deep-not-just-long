"""CLI entry point for Think Deep pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import typer
from rich.console import Console

if TYPE_CHECKING:
    import torch

app = typer.Typer(
    name="think-deep",
    help="DTR analysis and Think@n pipeline for LLM reasoning evaluation.",
    no_args_is_help=True,
)
console = Console()


def _extract_sequences(generate_output: object) -> torch.Tensor:
    """Extract the sequences tensor from model.generate() output.

    When output_hidden_states=True is set on the model config,
    generate() returns a GenerateDecoderOnlyOutput object with a
    .sequences attribute instead of a plain tensor.
    """
    import torch

    if isinstance(generate_output, torch.Tensor):
        return generate_output
    # GenerateDecoderOnlyOutput or similar structured output
    return generate_output.sequences  # type: ignore[union-attr]


@app.command()
def doctor() -> None:
    """Check environment, packages, and model availability."""
    from think_deep.utils.env import get_environment_info

    info = get_environment_info()
    console.print("[bold]Environment Diagnostics[/bold]")
    for key, value in info.items():
        console.print(f"  {key}: {value}")


@app.command()
def download(
    model: str = typer.Option("Qwen/Qwen2.5-7B-Instruct", help="HuggingFace model ID"),
    revision: str = typer.Option("main", help="Model revision"),
) -> None:
    """Download and cache a model from HuggingFace."""
    from think_deep.model.resolver import download_model

    console.print(f"Downloading {model} (revision: {revision})...")
    path = download_model(model, revision=revision)
    console.print(f"Cached at: {path}")


@app.command()
def generate(
    prompt: str = typer.Argument(help="Input prompt"),
    profile: str = typer.Option("portable-research", help="Execution profile"),
    output: str = typer.Option("output.json", help="Output file path"),
) -> None:
    """Generate a response, extract hidden states, and compute DTR analysis."""
    import numpy as np
    import torch

    from think_deep.analysis.dtr import classify_deep_thinking, jsd, sequence_dtr, settling_depth
    from think_deep.analysis.extractor import compute_layer_distances, extract_hidden_states, load_model_and_tokenizer
    from think_deep.analysis.report import SequenceReport, TokenReport, save_report
    from think_deep.config import ThinkDeepConfig
    from think_deep.profiles import get_profile
    from think_deep.utils.env import get_torch_device
    from think_deep.utils.reproducibility import set_all_seeds

    cfg = ThinkDeepConfig()
    prof = get_profile(profile)
    set_all_seeds(cfg.seed)

    # Use CPU for tiny models, otherwise auto-detect
    device = "cpu" if prof.model_id == "sshleifer/tiny-gpt2" else get_torch_device()
    dtype = torch.float32 if device == "cpu" else torch.float16

    console.print(f"Loading model {prof.model_id} on {device}...")
    model, tokenizer = load_model_and_tokenizer(prof.model_id, device=device, dtype=dtype)

    try:
        # Generate tokens
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            raw_output = model.generate(
                input_ids,
                max_new_tokens=prof.max_new_tokens,
                do_sample=True,
                temperature=prof.temperature,
                top_p=prof.top_p,
            )

        sequences = _extract_sequences(raw_output)
        generated_ids = sequences[0][input_ids.shape[1] :].tolist()
        generated_text = tokenizer.decode(generated_ids)
        console.print(f"Generated {len(generated_ids)} tokens")

        if not generated_ids:
            console.print("[yellow]No tokens generated. Try a different prompt or increase max_new_tokens.[/yellow]")
            return

        # Extract hidden states and compute layer distances
        console.print("Analyzing hidden states...")
        analysis = extract_hidden_states(model, tokenizer, prompt, generated_ids, device=device)
        distances = compute_layer_distances(analysis, jsd)

        # Compute per-token DTR metrics
        token_reports: list[TokenReport] = []
        settling_depths: list[int] = []
        for t, token in enumerate(analysis.tokens):
            sd = settling_depth(distances[t], gamma=cfg.dtr_gamma)
            is_deep = classify_deep_thinking(sd, analysis.num_layers, rho=cfg.dtr_rho)
            settling_depths.append(sd)
            token_reports.append(
                TokenReport(
                    position=t,
                    token_id=token.token_id,
                    token_str=token.token_str,
                    settling_depth=sd,
                    is_deep_thinking=is_deep,
                    layer_distances=distances[t].tolist(),
                )
            )

        dtr = sequence_dtr(np.array(settling_depths), analysis.num_layers, rho=cfg.dtr_rho)
        num_deep = sum(1 for t in token_reports if t.is_deep_thinking)

        report = SequenceReport(
            model_id=prof.model_id,
            input_text=prompt,
            generated_text=generated_text,
            num_layers=analysis.num_layers,
            num_tokens=len(generated_ids),
            dtr=dtr,
            num_deep_thinking=num_deep,
            gamma=cfg.dtr_gamma,
            rho=cfg.dtr_rho,
            tokens=token_reports,
        )

        save_report(report, output)
        console.print(f"DTR: {dtr:.4f} ({num_deep}/{len(token_reports)} deep-thinking tokens)")
        console.print(f"Report saved to {output}")
    finally:
        del model


@app.command()
def analyze(
    input_file: str = typer.Option(..., "--input", help="Input JSON from generate"),
    output: str = typer.Option("analysis.json", help="Output analysis file"),
) -> None:
    """Run DTR analysis on a previously generated report."""
    import json

    console.print(f"Loading report from {input_file}...")
    with open(input_file) as f:
        data = json.load(f)

    model_id = data.get("model_id", "unknown")
    dtr = data.get("dtr", "N/A")
    num_deep = data.get("num_deep_thinking", "N/A")
    num_tokens = data.get("num_tokens", "N/A")
    gamma = data.get("gamma", "N/A")
    rho = data.get("rho", "N/A")

    console.print(f"Model: {model_id}")
    console.print(f"DTR: {dtr}")
    console.print(f"Deep-thinking tokens: {num_deep}/{num_tokens}")
    console.print(f"Gamma: {gamma}, Rho: {rho}")

    if "tokens" in data:
        n_tokens = len(data["tokens"])
        deep_tokens = [t for t in data["tokens"] if t.get("is_deep_thinking")]
        console.print(f"Token details: {n_tokens} tokens, {len(deep_tokens)} deep-thinking")

    console.print(f"Analysis complete for {input_file}")


@app.command()
def thinkn(
    question: str = typer.Option(..., help="Question to evaluate"),
    n: int = typer.Option(8, help="Number of candidates"),
    eta: int = typer.Option(50, help="Top percentage to select"),
    profile: str = typer.Option("portable-research", help="Execution profile"),
) -> None:
    """Run Think@n pipeline: generate n candidates, score by DTR, select, vote."""
    import torch

    from think_deep.analysis.dtr import jsd
    from think_deep.analysis.extractor import compute_layer_distances, extract_hidden_states, load_model_and_tokenizer
    from think_deep.config import ThinkDeepConfig
    from think_deep.evaluation.parsers import parse_answer
    from think_deep.profiles import get_profile
    from think_deep.thinkn.scorer import score_full_dtr
    from think_deep.thinkn.selector import CandidateScore, select_top_eta
    from think_deep.thinkn.voter import majority_vote
    from think_deep.utils.env import get_torch_device
    from think_deep.utils.reproducibility import set_all_seeds

    cfg = ThinkDeepConfig()
    prof = get_profile(profile)

    device = "cpu" if prof.model_id == "sshleifer/tiny-gpt2" else get_torch_device()
    dtype = torch.float32 if device == "cpu" else torch.float16

    console.print(f"Think@{n} with eta={eta}%, profile='{profile}'")
    console.print(f"Loading model {prof.model_id} on {device}...")
    model, tokenizer = load_model_and_tokenizer(prof.model_id, device=device, dtype=dtype)

    try:
        candidates: list[CandidateScore] = []

        for i in range(n):
            set_all_seeds(cfg.seed + i)
            console.print(f"  Generating candidate {i + 1}/{n}...")

            input_ids = tokenizer.encode(question, return_tensors="pt").to(device)
            with torch.no_grad():
                raw_output = model.generate(
                    input_ids,
                    max_new_tokens=prof.max_new_tokens,
                    do_sample=True,
                    temperature=prof.temperature,
                    top_p=prof.top_p,
                )

            sequences = _extract_sequences(raw_output)
            generated_ids = sequences[0][input_ids.shape[1] :].tolist()
            generated_text = tokenizer.decode(generated_ids)

            if not generated_ids:
                candidates.append(CandidateScore(index=i, answer=None, dtr_score=0.0, token_count=0))
                continue

            # Extract hidden states and compute DTR
            analysis = extract_hidden_states(model, tokenizer, question, generated_ids, device=device)
            distances = compute_layer_distances(analysis, jsd)
            dtr_result = score_full_dtr(distances, analysis.num_layers, gamma=cfg.dtr_gamma, rho=cfg.dtr_rho)

            answer = parse_answer(generated_text)
            candidates.append(
                CandidateScore(
                    index=i,
                    answer=answer,
                    dtr_score=dtr_result.dtr,
                    token_count=len(generated_ids),
                )
            )
            console.print(f"    DTR={dtr_result.dtr:.4f}, answer={answer}")

        # Select top-eta% by DTR
        selection = select_top_eta(candidates, eta_pct=eta)
        console.print(
            f"\nSelected {len(selection.selected)}/{len(candidates)} "
            f"candidates (threshold DTR={selection.threshold_dtr:.4f})"
        )

        # Majority vote on selected candidates
        selected_answers = [c.answer for c in selection.selected]
        vote = majority_vote(selected_answers)

        console.print(f"Vote result: {vote.winner} ({vote.valid_votes}/{vote.total_votes} valid votes)")
        if vote.answer_counts:
            for answer, count in sorted(vote.answer_counts.items(), key=lambda x: -x[1]):
                console.print(f"  '{answer}': {count} votes")
    finally:
        del model


@app.command()
def evaluate(
    dataset: str = typer.Option(..., help="JSONL dataset path"),
    preset: str = typer.Option("math", help="Prompt preset (math, gpqa)"),
    n: int = typer.Option(8, help="Candidates per question"),
    profile: str = typer.Option("portable-research", help="Execution profile"),
    output: str = typer.Option("results/", help="Output directory"),
) -> None:
    """Run evaluation pipeline on a dataset."""
    import json
    from pathlib import Path

    import torch

    from think_deep.analysis.dtr import jsd
    from think_deep.analysis.extractor import compute_layer_distances, extract_hidden_states, load_model_and_tokenizer
    from think_deep.config import ThinkDeepConfig
    from think_deep.evaluation.dataset import load_dataset, save_results
    from think_deep.evaluation.parsers import parse_answer
    from think_deep.evaluation.prompts import format_prompt
    from think_deep.evaluation.scorer import ScoreResult, accuracy, score_response
    from think_deep.profiles import get_profile
    from think_deep.thinkn.scorer import score_full_dtr
    from think_deep.thinkn.selector import CandidateScore, select_top_eta
    from think_deep.thinkn.voter import majority_vote
    from think_deep.utils.env import get_torch_device
    from think_deep.utils.reproducibility import set_all_seeds

    cfg = ThinkDeepConfig()
    prof = get_profile(profile)

    device = "cpu" if prof.model_id == "sshleifer/tiny-gpt2" else get_torch_device()
    dtype = torch.float32 if device == "cpu" else torch.float16

    console.print(f"Evaluating {dataset} with preset={preset}, n={n}, profile='{profile}'")

    problems = load_dataset(dataset)
    console.print(f"Loaded {len(problems)} problems")

    console.print(f"Loading model {prof.model_id} on {device}...")
    model, tokenizer = load_model_and_tokenizer(prof.model_id, device=device, dtype=dtype)

    try:
        all_results: list[dict[str, object]] = []
        score_results: list[ScoreResult] = []

        for p_idx, problem in enumerate(problems):
            console.print(f"\nProblem {p_idx + 1}/{len(problems)}: {problem.question[:60]}...")
            formatted = format_prompt(problem.question, preset=preset)

            if n == 1:
                # Single generation mode
                set_all_seeds(cfg.seed)
                input_ids = tokenizer.encode(formatted, return_tensors="pt").to(device)
                with torch.no_grad():
                    raw_output = model.generate(
                        input_ids,
                        max_new_tokens=prof.max_new_tokens,
                        do_sample=True,
                        temperature=prof.temperature,
                        top_p=prof.top_p,
                    )
                sequences = _extract_sequences(raw_output)
                generated_ids = sequences[0][input_ids.shape[1] :].tolist()
                generated_text = tokenizer.decode(generated_ids)

                # Compute DTR
                dtr_val = 0.0
                if generated_ids:
                    analysis = extract_hidden_states(model, tokenizer, formatted, generated_ids, device=device)
                    distances = compute_layer_distances(analysis, jsd)
                    dtr_result = score_full_dtr(
                        distances, analysis.num_layers, gamma=cfg.dtr_gamma, rho=cfg.dtr_rho
                    )
                    dtr_val = dtr_result.dtr

                sr = score_response(generated_text, problem.expected_answer)
                score_results.append(sr)

                result_entry: dict[str, object] = {
                    "question": problem.question,
                    "expected": problem.expected_answer,
                    "predicted": sr.predicted,
                    "correct": sr.correct,
                    "dtr": dtr_val,
                    "output": generated_text,
                }
                all_results.append(result_entry)
                status = "[green]CORRECT[/green]" if sr.correct else "[red]WRONG[/red]"
                console.print(
                    f"  {status} (predicted={sr.predicted}, "
                    f"expected={problem.expected_answer}, DTR={dtr_val:.4f})"
                )
            else:
                # Think@n mode
                cand_scores: list[CandidateScore] = []

                for i in range(n):
                    set_all_seeds(cfg.seed + i)
                    input_ids = tokenizer.encode(formatted, return_tensors="pt").to(device)
                    with torch.no_grad():
                        raw_output = model.generate(
                            input_ids,
                            max_new_tokens=prof.max_new_tokens,
                            do_sample=True,
                            temperature=prof.temperature,
                            top_p=prof.top_p,
                        )
                    sequences = _extract_sequences(raw_output)
                    generated_ids = sequences[0][input_ids.shape[1] :].tolist()
                    generated_text = tokenizer.decode(generated_ids)

                    dtr_val = 0.0
                    if generated_ids:
                        analysis = extract_hidden_states(model, tokenizer, formatted, generated_ids, device=device)
                        distances = compute_layer_distances(analysis, jsd)
                        dtr_result = score_full_dtr(
                            distances, analysis.num_layers, gamma=cfg.dtr_gamma, rho=cfg.dtr_rho
                        )
                        dtr_val = dtr_result.dtr

                    answer = parse_answer(generated_text)
                    cand_scores.append(
                        CandidateScore(index=i, answer=answer, dtr_score=dtr_val, token_count=len(generated_ids))
                    )

                # Select and vote
                selection = select_top_eta(cand_scores, eta_pct=cfg.thinkn_top_pct)
                selected_answers = [c.answer for c in selection.selected]
                vote = majority_vote(selected_answers)

                # Score the voted answer
                voted_output = vote.winner or ""
                sr = score_response(voted_output, problem.expected_answer)
                score_results.append(sr)

                result_entry = {
                    "question": problem.question,
                    "expected": problem.expected_answer,
                    "predicted": sr.predicted,
                    "correct": sr.correct,
                    "voted_answer": vote.winner,
                    "n_candidates": n,
                    "n_selected": len(selection.selected),
                }
                all_results.append(result_entry)
                status = "[green]CORRECT[/green]" if sr.correct else "[red]WRONG[/red]"
                console.print(f"  {status} (voted={vote.winner}, expected={problem.expected_answer})")

        # Summary
        acc = accuracy(score_results)
        n_correct = sum(1 for r in score_results if r.correct)
        console.print(f"\n[bold]Accuracy: {acc:.4f} ({n_correct}/{len(score_results)})[/bold]")

        # Save results
        output_dir = Path(output)
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path = str(output_dir / "results.jsonl")
        save_results(all_results, results_path)
        console.print(f"Results saved to {results_path}")

        # Save summary
        summary = {
            "model_id": prof.model_id,
            "dataset": dataset,
            "preset": preset,
            "n": n,
            "n_problems": len(problems),
            "accuracy": acc,
        }
        summary_path = output_dir / "summary.json"
        with summary_path.open("w") as f:
            json.dump(summary, f, indent=2)
        console.print(f"Summary saved to {summary_path}")
    finally:
        del model


if __name__ == "__main__":
    app()
