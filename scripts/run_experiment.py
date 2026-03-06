#!/usr/bin/env python3
"""Run Think Deep experiments: Correlation and Think@n modes.

Uses a single model load (with output_hidden_states=True) for both
generation and teacher-forcing analysis to minimize memory usage.

Usage:
    # Smoke test (5 questions, 2 samples, 512 tokens)
    python scripts/run_experiment.py \
      --mode correlation \
      --dataset data/gpqa_diamond.jsonl \
      --model Qwen/Qwen3-4B-Thinking-2507 \
      --n 2 --max-tokens 512 --max-questions 5 \
      --output-dir results/smoke/

    # Full correlation (~3.3 days on M1 Max)
    python scripts/run_experiment.py \
      --mode correlation \
      --dataset data/gpqa_diamond.jsonl \
      --model Qwen/Qwen3-4B-Thinking-2507 \
      --n 25 --max-tokens 8192 \
      --temperature 0.6 --top-p 0.95 \
      --gamma 0.5 --rho 0.85 \
      --output-dir results/gpqa_diamond/correlation/

    # Think@n (trial=1 first, ~6.2 days on M1 Max)
    python scripts/run_experiment.py \
      --mode thinkn \
      --dataset data/gpqa_diamond.jsonl \
      --model Qwen/Qwen3-4B-Thinking-2507 \
      --n 48 --trials 1 --eta 50 --prefix 50 \
      --max-tokens 8192 \
      --output-dir results/gpqa_diamond/thinkn/
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random as rng_module
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from think_deep.analysis.baselines import (
    avg_log_prob,
    neg_entropy,
    neg_perplexity,
    reverse_token_count,
    self_certainty,
    token_count,
)
from think_deep.analysis.dtr import jsd, sequence_dtr, settling_depth
from think_deep.analysis.extractor import load_model_and_tokenizer
from think_deep.evaluation.correlation import pearson_correlation
from think_deep.evaluation.dataset import load_dataset
from think_deep.evaluation.parsers import answers_equal
from think_deep.evaluation.prompts import format_prompt
from think_deep.evaluation.scorer import score_response
from think_deep.thinkn.voter import majority_vote

logger = logging.getLogger("think_deep.experiment")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def get_device() -> str:
    """Detect best available torch device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_tokens: int = 8192,
    temperature: float = 0.6,
    top_p: float = 0.95,
    seed: int | None = None,
    device: str = "cpu",
) -> tuple[str, list[int]]:
    """Generate a single response. Returns (text, token_ids)."""
    if seed is not None:
        torch.manual_seed(seed)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_length = inputs["input_ids"].shape[1]

    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if temperature > 0:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p

    # Disable hidden states during generation for speed
    model.config.output_hidden_states = False
    try:
        with torch.no_grad():
            output = model.generate(inputs["input_ids"], **generate_kwargs)
    finally:
        model.config.output_hidden_states = True

    new_token_ids = output[0][input_length:].tolist()
    generated_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)
    return generated_text, new_token_ids


# ---------------------------------------------------------------------------
# Analysis (memory-efficient: one token at a time through lm_head)
# ---------------------------------------------------------------------------


def analyze_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    generated_ids: list[int],
    device: str,
    gamma: float = 0.5,
) -> dict[str, Any]:
    """Compute DTR components and baseline inputs via teacher-forcing.

    Processes each token individually through lm_head to avoid
    materializing (num_tokens × num_layers × vocab_size) in memory.

    Returns:
        settling_depths: list[int]
        num_layers: int
        log_probs: list[float]
        final_distributions: np.ndarray of shape (num_tokens, vocab_size)
    """
    prompt_ids = tokenizer.encode(prompt, return_tensors="pt").squeeze().tolist()
    if isinstance(prompt_ids, int):
        prompt_ids = [prompt_ids]

    # Teacher-forced input: prompt + generated[:-1]
    input_ids = prompt_ids + generated_ids[:-1]
    input_tensor = torch.tensor([input_ids], device=device)

    with torch.no_grad():
        outputs = model(input_tensor)

    hidden_states = outputs.hidden_states  # tuple of (L+1) tensors
    num_layers = len(hidden_states) - 1
    lm_head = model.lm_head
    prompt_len = len(prompt_ids)

    settling_depths_list: list[int] = []
    log_probs_list: list[float] = []
    final_distributions_list: list[np.ndarray] = []

    seq_len = hidden_states[0].shape[1]

    for j, tok_id in enumerate(generated_ids):
        pos = prompt_len - 1 + j
        if pos >= seq_len:
            break

        # Final layer distribution
        h_final = hidden_states[num_layers][0, pos, :]
        logits_final = lm_head(h_final.unsqueeze(0)).squeeze(0)
        probs_final = torch.softmax(logits_final, dim=-1).detach().cpu().numpy()

        # Per-layer JSD with final layer
        layer_jsds = np.zeros(num_layers)
        for layer_idx in range(num_layers):
            h = hidden_states[layer_idx + 1][0, pos, :]
            logits_l = lm_head(h.unsqueeze(0)).squeeze(0)
            probs_l = torch.softmax(logits_l, dim=-1).detach().cpu().numpy()
            layer_jsds[layer_idx] = jsd(probs_l, probs_final)

        sd = settling_depth(layer_jsds, gamma=gamma)
        settling_depths_list.append(sd)

        log_prob = float(np.log(max(float(probs_final[tok_id]), 1e-12)))
        log_probs_list.append(log_prob)
        final_distributions_list.append(probs_final)

    final_dists = (
        np.stack(final_distributions_list)
        if final_distributions_list
        else np.empty((0, 0))
    )

    return {
        "settling_depths": settling_depths_list,
        "num_layers": num_layers,
        "log_probs": log_probs_list,
        "final_distributions": final_dists,
    }


def compute_all_metrics(
    analysis: dict[str, Any],
    token_ids: list[int],
    rho: float = 0.85,
) -> dict[str, float]:
    """Compute all 7 metrics from analysis results."""
    settling_arr = np.array(analysis["settling_depths"])
    log_probs_arr = np.array(analysis["log_probs"])
    distributions = analysis["final_distributions"]
    num_layers = analysis["num_layers"]

    dtr_val = sequence_dtr(settling_arr, num_layers, rho=rho)

    return {
        "dtr": dtr_val,
        "token_count": token_count(token_ids),
        "reverse_token_count": reverse_token_count(token_ids),
        "avg_log_prob": avg_log_prob(log_probs_arr),
        "neg_perplexity": neg_perplexity(log_probs_arr),
        "neg_entropy": neg_entropy(distributions) if distributions.size > 0 else 0.0,
        "self_certainty": self_certainty(distributions) if distributions.size > 0 else 0.0,
    }


_EMPTY_METRICS: dict[str, float] = {
    "dtr": 0.0,
    "token_count": 0,
    "reverse_token_count": 0,
    "avg_log_prob": 0.0,
    "neg_perplexity": 0.0,
    "neg_entropy": 0.0,
    "self_certainty": 0.0,
}


# ---------------------------------------------------------------------------
# Correlation experiment
# ---------------------------------------------------------------------------


def run_correlation(args: argparse.Namespace) -> None:
    """Run correlation experiment: n samples per question, compute Pearson r."""
    problems = load_dataset(args.dataset)
    if args.max_questions:
        problems = problems[: args.max_questions]

    logger.info("Loaded %d problems", len(problems))

    device = get_device()
    logger.info("Using device: %s", device)

    dtype = torch.float16 if device != "cpu" else torch.float32
    model, tokenizer = load_model_and_tokenizer(args.model, device=device, dtype=dtype)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for q_idx, problem in enumerate(problems):
        checkpoint_file = output_dir / f"q_{q_idx:04d}.json"

        if args.resume and checkpoint_file.exists():
            logger.info("[%d/%d] Skipping (checkpoint exists)", q_idx + 1, len(problems))
            continue

        prompt = _format_prompt(problem.question, tokenizer, args.chat_template)
        logger.info("[%d/%d] %s...", q_idx + 1, len(problems), problem.question[:80])

        samples: list[dict[str, Any]] = []
        for s_idx in range(args.n):
            seed = args.seed + q_idx * args.n + s_idx
            t0 = time.time()

            text, token_ids = generate_response(
                model,
                tokenizer,
                prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed,
                device=device,
            )
            gen_time = time.time() - t0

            score = score_response(text, problem.expected_answer)

            t1 = time.time()
            if token_ids:
                analysis = analyze_response(
                    model, tokenizer, prompt, token_ids, device, gamma=args.gamma
                )
                metrics = compute_all_metrics(analysis, token_ids, rho=args.rho)
            else:
                metrics = dict(_EMPTY_METRICS)
            analysis_time = time.time() - t1

            sample_result = {
                "sample_idx": s_idx,
                "text": text[:500],  # truncate for storage
                "num_tokens": len(token_ids),
                "predicted": score.predicted,
                "expected": score.expected,
                "correct": score.correct,
                "gen_time_s": round(gen_time, 2),
                "analysis_time_s": round(analysis_time, 2),
                **metrics,
            }
            samples.append(sample_result)

            logger.info(
                "  Sample %d/%d: %s DTR=%.3f tokens=%d gen=%.1fs ana=%.1fs",
                s_idx + 1,
                args.n,
                "OK" if score.correct else "WRONG",
                metrics["dtr"],
                len(token_ids),
                gen_time,
                analysis_time,
            )

        checkpoint = {
            "question_idx": q_idx,
            "question": problem.question[:200],
            "expected_answer": problem.expected_answer,
            "category": problem.category,
            "n_samples": len(samples),
            "samples": samples,
        }
        with checkpoint_file.open("w", encoding="utf-8") as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)

        logger.info("  Checkpoint saved: %s", checkpoint_file)

    logger.info("Computing correlations...")
    _compute_and_save_correlations(output_dir, len(problems))


def _compute_and_save_correlations(output_dir: Path, n_questions: int) -> None:
    """Aggregate per-question results and compute Pearson correlations."""
    metric_names = [
        "dtr",
        "token_count",
        "reverse_token_count",
        "avg_log_prob",
        "neg_perplexity",
        "neg_entropy",
        "self_certainty",
    ]
    all_metrics: dict[str, list[float]] = {k: [] for k in metric_names}
    all_correct: list[float] = []

    for q_idx in range(n_questions):
        checkpoint_file = output_dir / f"q_{q_idx:04d}.json"
        if not checkpoint_file.exists():
            continue
        with checkpoint_file.open("r") as f:
            data = json.load(f)
        for sample in data["samples"]:
            all_correct.append(1.0 if sample["correct"] else 0.0)
            for key in metric_names:
                all_metrics[key].append(float(sample[key]))

    if len(all_correct) < 3:
        logger.warning("Not enough data for correlation (need >= 3 samples)")
        return

    correct_arr = np.array(all_correct)

    correlations: dict[str, dict[str, float]] = {}
    for name in metric_names:
        values_arr = np.array(all_metrics[name])
        r, p_val = pearson_correlation(values_arr, correct_arr)
        correlations[name] = {"pearson_r": round(r, 4), "p_value": round(p_val, 6)}
        logger.info("  %s: r=%.4f, p=%.4e", name, r, p_val)

    summary = {
        "n_questions": n_questions,
        "n_samples": len(all_correct),
        "accuracy": round(float(np.mean(correct_arr)), 4),
        "correlations": correlations,
    }

    summary_file = output_dir / "correlation_summary.json"
    with summary_file.open("w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Correlation summary saved: %s", summary_file)


# ---------------------------------------------------------------------------
# Think@n experiment
# ---------------------------------------------------------------------------


def run_thinkn(args: argparse.Namespace) -> None:
    """Run Think@n experiment with multiple selection methods."""
    problems = load_dataset(args.dataset)
    if args.max_questions:
        problems = problems[: args.max_questions]

    logger.info("Loaded %d problems", len(problems))

    device = get_device()
    logger.info("Using device: %s", device)

    dtype = torch.float16 if device != "cpu" else torch.float32
    model, tokenizer = load_model_and_tokenizer(args.model, device=device, dtype=dtype)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for q_idx, problem in enumerate(problems):
        prompt = _format_prompt(problem.question, tokenizer, args.chat_template)

        for trial in range(args.trials):
            checkpoint_file = output_dir / f"q_{q_idx:04d}_t_{trial:02d}.json"

            if args.resume and checkpoint_file.exists():
                logger.info("[Q%d T%d] Skipping (checkpoint exists)", q_idx + 1, trial + 1)
                continue

            logger.info(
                "[Q%d/%d T%d/%d] Generating %d candidates...",
                q_idx + 1,
                len(problems),
                trial + 1,
                args.trials,
                args.n,
            )

            candidates_data: list[dict[str, Any]] = []
            for c_idx in range(args.n):
                seed = args.seed + q_idx * args.n * args.trials + trial * args.n + c_idx

                text, token_ids = generate_response(
                    model,
                    tokenizer,
                    prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=seed,
                    device=device,
                )

                score = score_response(text, problem.expected_answer)

                if token_ids:
                    analysis = analyze_response(
                        model, tokenizer, prompt, token_ids, device, gamma=args.gamma
                    )
                    metrics = compute_all_metrics(analysis, token_ids, rho=args.rho)

                    # Prefix DTR
                    prefix_len = min(args.prefix, len(analysis["settling_depths"]))
                    prefix_depths = np.array(analysis["settling_depths"][:prefix_len])
                    prefix_dtr = sequence_dtr(
                        prefix_depths, analysis["num_layers"], rho=args.rho
                    )
                    metrics["prefix_dtr"] = prefix_dtr
                else:
                    metrics = {**_EMPTY_METRICS, "prefix_dtr": 0.0}

                candidates_data.append(
                    {
                        "index": c_idx,
                        "text": text[:500],
                        "num_tokens": len(token_ids),
                        "predicted": score.predicted,
                        "expected": score.expected,
                        "correct": score.correct,
                        **metrics,
                    }
                )

                if (c_idx + 1) % 10 == 0 or c_idx == args.n - 1:
                    logger.info("  Candidate %d/%d done", c_idx + 1, args.n)

            # Apply selection methods
            results = _apply_thinkn_methods(
                candidates_data,
                problem.expected_answer,
                eta_pct=args.eta,
                prefix_len=args.prefix,
                seed=args.seed + q_idx * args.trials + trial,
            )

            checkpoint = {
                "question_idx": q_idx,
                "trial": trial,
                "question": problem.question[:200],
                "expected_answer": problem.expected_answer,
                "n_candidates": len(candidates_data),
                "candidates": [
                    {k: v for k, v in c.items() if k != "text"} for c in candidates_data
                ],
                "results": results,
            }
            with checkpoint_file.open("w", encoding="utf-8") as f:
                json.dump(checkpoint, f, ensure_ascii=False, indent=2)

            correct_keys = [k for k in results if k.endswith("_correct")]
            summary_str = " | ".join(f"{k}={results[k]}" for k in correct_keys[:5])
            logger.info("  Results: %s", summary_str)

    logger.info("Aggregating results...")
    _aggregate_thinkn_results(output_dir, len(problems), args.trials)


def _apply_thinkn_methods(
    candidates: list[dict[str, Any]],
    expected: str,
    eta_pct: int = 50,
    prefix_len: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply all Think@n selection methods and return results."""
    n = len(candidates)
    n_select = max(1, math.ceil(eta_pct / 100.0 * n))

    def _select_and_vote(metric_key: str) -> tuple[str | None, bool]:
        """Select top-eta% by metric (higher=better), then majority vote."""
        sorted_c = sorted(candidates, key=lambda c: c[metric_key], reverse=True)
        selected = sorted_c[:n_select]
        answers = [c["predicted"] for c in selected]
        vote = majority_vote(answers)
        correct = vote.winner is not None and answers_equal(vote.winner, expected)
        return vote.winner, correct

    # Cons@n: majority vote of ALL candidates
    all_answers = [c["predicted"] for c in candidates]
    cons_vote = majority_vote(all_answers)
    cons_correct = cons_vote.winner is not None and answers_equal(
        cons_vote.winner, expected
    )

    # Mean@n: random eta% selection averaged over 100 draws
    rng = rng_module.Random(seed)
    mean_correct_count = 0
    n_draws = 100
    for _ in range(n_draws):
        sampled = rng.sample(candidates, min(n_select, n))
        answers = [c["predicted"] for c in sampled]
        vote = majority_vote(answers)
        if vote.winner is not None and answers_equal(vote.winner, expected):
            mean_correct_count += 1
    mean_correct_rate = mean_correct_count / n_draws

    # Metric-based selection methods (all: higher = better)
    _, long_correct = _select_and_vote("token_count")
    _, short_correct = _select_and_vote("reverse_token_count")
    _, sc_correct = _select_and_vote("self_certainty")
    _, lp_correct = _select_and_vote("avg_log_prob")
    _, npp_correct = _select_and_vote("neg_perplexity")
    _, ne_correct = _select_and_vote("neg_entropy")
    _, dtr_correct = _select_and_vote("dtr")
    _, pdtr_correct = _select_and_vote("prefix_dtr")

    # Cost: full tokens for all vs Think@n (selected=full, rejected=prefix)
    total_full_tokens = sum(c["num_tokens"] for c in candidates)
    sorted_by_dtr = sorted(candidates, key=lambda c: c["dtr"], reverse=True)
    selected_tokens = sum(c["num_tokens"] for c in sorted_by_dtr[:n_select])
    rejected_prefix = sum(
        min(c["num_tokens"], prefix_len) for c in sorted_by_dtr[n_select:]
    )
    thinkn_cost = selected_tokens + rejected_prefix

    return {
        "cons_correct": cons_correct,
        "mean_correct_rate": round(mean_correct_rate, 4),
        "long_correct": long_correct,
        "short_correct": short_correct,
        "self_certainty_correct": sc_correct,
        "avg_log_prob_correct": lp_correct,
        "neg_perplexity_correct": npp_correct,
        "neg_entropy_correct": ne_correct,
        "dtr_correct": dtr_correct,
        "prefix_dtr_correct": pdtr_correct,
        "total_tokens": total_full_tokens,
        "thinkn_cost_tokens": thinkn_cost,
    }


def _aggregate_thinkn_results(
    output_dir: Path, n_questions: int, n_trials: int
) -> None:
    """Aggregate Think@n results across all questions and trials."""
    method_keys = [
        "cons",
        "mean",
        "long",
        "short",
        "self_certainty",
        "avg_log_prob",
        "neg_perplexity",
        "neg_entropy",
        "dtr",
        "prefix_dtr",
    ]
    method_correct: dict[str, list[float]] = {k: [] for k in method_keys}
    total_tokens_list: list[int] = []
    thinkn_cost_list: list[int] = []

    for q_idx in range(n_questions):
        for trial in range(n_trials):
            checkpoint_file = output_dir / f"q_{q_idx:04d}_t_{trial:02d}.json"
            if not checkpoint_file.exists():
                continue
            with checkpoint_file.open("r") as f:
                data = json.load(f)

            results = data["results"]
            method_correct["cons"].append(1.0 if results["cons_correct"] else 0.0)
            method_correct["mean"].append(results["mean_correct_rate"])
            method_correct["long"].append(1.0 if results["long_correct"] else 0.0)
            method_correct["short"].append(1.0 if results["short_correct"] else 0.0)
            method_correct["self_certainty"].append(
                1.0 if results["self_certainty_correct"] else 0.0
            )
            method_correct["avg_log_prob"].append(
                1.0 if results["avg_log_prob_correct"] else 0.0
            )
            method_correct["neg_perplexity"].append(
                1.0 if results["neg_perplexity_correct"] else 0.0
            )
            method_correct["neg_entropy"].append(
                1.0 if results["neg_entropy_correct"] else 0.0
            )
            method_correct["dtr"].append(1.0 if results["dtr_correct"] else 0.0)
            method_correct["prefix_dtr"].append(
                1.0 if results["prefix_dtr_correct"] else 0.0
            )
            total_tokens_list.append(results["total_tokens"])
            thinkn_cost_list.append(results["thinkn_cost_tokens"])

    summary: dict[str, Any] = {
        "n_questions": n_questions,
        "n_trials": n_trials,
        "n_evaluations": len(method_correct["cons"]),
    }

    for method in method_keys:
        values = method_correct[method]
        if values:
            summary[f"{method}_accuracy"] = round(float(np.mean(values)), 4)
            summary[f"{method}_std"] = round(float(np.std(values)), 4)

    if total_tokens_list:
        avg_total = float(np.mean(total_tokens_list))
        avg_cost = float(np.mean(thinkn_cost_list))
        summary["avg_total_tokens"] = round(avg_total, 1)
        summary["avg_thinkn_cost_tokens"] = round(avg_cost, 1)
        summary["cost_reduction_pct"] = round(
            (1 - avg_cost / max(avg_total, 1)) * 100, 1
        )

    summary_file = output_dir / "thinkn_summary.json"
    with summary_file.open("w") as f:
        json.dump(summary, f, indent=2)

    logger.info("Think@n summary saved: %s", summary_file)
    for method in method_keys:
        values = method_correct[method]
        if values:
            logger.info("  %s: %.4f", method, float(np.mean(values)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_prompt(question: str, tokenizer: Any, use_chat_template: bool) -> str:
    """Format question with GPQA template, optionally wrapped in chat template."""
    prompt = format_prompt(question, preset="gpqa")
    if use_chat_template:
        messages = [{"role": "user", "content": prompt}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Think Deep experiment runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--mode", choices=["correlation", "thinkn"], required=True, help="Experiment mode"
    )
    parser.add_argument("--dataset", type=str, required=True, help="Path to JSONL dataset")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model ID")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory")

    # Sampling
    parser.add_argument("--n", type=int, default=25, help="Samples per question")
    parser.add_argument("--max-tokens", type=int, default=8192, help="Max generation tokens")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)

    # DTR
    parser.add_argument("--gamma", type=float, default=0.5, help="Settling threshold")
    parser.add_argument("--rho", type=float, default=0.85, help="Deep-thinking threshold")

    # Think@n
    parser.add_argument("--trials", type=int, default=10, help="Trials (thinkn mode)")
    parser.add_argument("--eta", type=int, default=50, help="Top-eta%% selection")
    parser.add_argument("--prefix", type=int, default=50, help="Prefix length for prefix-DTR")

    # Execution
    parser.add_argument("--max-questions", type=int, default=0, help="Limit questions (0=all)")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints")
    parser.add_argument("--chat-template", action="store_true", help="Use chat template")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.max_questions == 0:
        args.max_questions = None

    logger.info("Mode: %s", args.mode)
    logger.info("Model: %s", args.model)
    logger.info("Dataset: %s", args.dataset)
    logger.info(
        "n=%d, max_tokens=%d, T=%.1f, top_p=%.2f, gamma=%.2f, rho=%.2f",
        args.n,
        args.max_tokens,
        args.temperature,
        args.top_p,
        args.gamma,
        args.rho,
    )

    if args.mode == "correlation":
        run_correlation(args)
    elif args.mode == "thinkn":
        logger.info("trials=%d, eta=%d%%, prefix=%d", args.trials, args.eta, args.prefix)
        run_thinkn(args)


if __name__ == "__main__":
    main()
