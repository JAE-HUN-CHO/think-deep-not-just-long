# Think Deep, Not Just Long

Reimplementation of ["Think Deep, Not Just Long: Measuring LLM Reasoning Effort via Deep-Thinking Tokens"](https://arxiv.org/abs/2602.13517) (Google Research, 2026).

This project provides an end-to-end pipeline for DTR (Deep-Thinking Ratio) analysis, Think@n candidate selection, and evaluation on reasoning benchmarks.

## What is DTR?

DTR measures how much a language model "thinks deeply" by analyzing hidden state convergence across layers. For each generated token:

1. **Hidden states** are extracted from every layer via teacher-forcing
2. **Layer-wise JSD** (Jensen-Shannon Divergence) is computed between adjacent layers' softmax distributions
3. **Settling depth** identifies the earliest layer where the token's prediction stabilizes
4. Tokens with high settling depth (>= `ceil(rho * num_layers)`) are classified as **deep-thinking tokens**
5. **DTR** = fraction of deep-thinking tokens in a sequence

Higher DTR correlates with better reasoning performance, enabling quality-aware candidate selection (Think@n).

## Quick Start

```bash
# Install
git clone https://github.com/JAE-HUN-CHO/think-deep-not-just-long.git
cd think-deep-not-just-long
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Apple Silicon users (MLX support)
pip install -e ".[dev,mlx]"

# Environment check
think-deep doctor

# Run smoke test
think-deep generate "Hello world" --profile smoke-cpu --output smoke.json
think-deep analyze --input smoke.json
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `think-deep doctor` | Check environment, packages, model availability |
| `think-deep download` | Download and cache a HuggingFace model |
| `think-deep generate` | Generate text + compute per-token DTR analysis |
| `think-deep analyze` | Display DTR analysis from a saved report |
| `think-deep thinkn` | Run Think@n pipeline (generate, score, select, vote) |
| `think-deep evaluate` | Run evaluation on a JSONL dataset |

### Examples

```bash
# Generate with specific model profile
think-deep generate "Solve: What is 7 * 8?" \
  --profile portable-research \
  --output result.json

# Think@n: generate 8 candidates, select top 50% by DTR, majority vote
think-deep thinkn \
  --question "What is the sum of the first 10 prime numbers?" \
  --n 8 --eta 50 \
  --profile smoke-cpu

# Evaluate on a dataset
think-deep evaluate \
  --dataset data/problems.jsonl \
  --preset math \
  --n 8 \
  --profile portable-research
```

## Architecture

```
think-deep-not-just-long/
├── src/think_deep/
│   ├── cli.py                 # Typer CLI entry point
│   ├── config.py              # Pydantic settings (env vars)
│   ├── profiles.py            # Execution profiles
│   ├── analysis/
│   │   ├── dtr.py             # JSD, settling depth, DTR (pure math)
│   │   ├── baselines.py       # log_prob, perplexity, entropy, self_certainty
│   │   ├── extractor.py       # Hidden state extraction + LM head projection
│   │   └── report.py          # TokenReport / SequenceReport
│   ├── serving/
│   │   ├── base.py            # ServingBackend ABC
│   │   ├── mlx_backend.py     # MLX-LM server adapter (Apple Silicon)
│   │   ├── vllm_backend.py    # vLLM server adapter (GPU/CPU)
│   │   ├── transformers_backend.py  # In-process HF inference
│   │   ├── client.py          # OpenAI-compatible HTTP client
│   │   └── selector.py        # Auto-select backend by environment
│   ├── thinkn/
│   │   ├── scorer.py          # Full-DTR / prefix-DTR scoring
│   │   ├── selector.py        # Top-eta% selection
│   │   ├── voter.py           # Majority vote + tie-break
│   │   ├── sampler.py         # N-candidate generation
│   │   └── cost.py            # Token cost accounting
│   ├── evaluation/
│   │   ├── dataset.py         # JSONL loader
│   │   ├── prompts.py         # MATH / GPQA templates
│   │   ├── parsers.py         # \boxed{} answer extraction
│   │   ├── scorer.py          # Correctness scoring
│   │   ├── correlation.py     # Pearson + binning
│   │   └── reporter.py        # JSON/CSV export
│   ├── model/
│   │   ├── resolver.py        # HF model download/cache
│   │   └── info.py            # Model metadata extraction
│   └── utils/
│       ├── env.py             # Environment detection
│       ├── logging.py         # Structured logging
│       └── reproducibility.py # Seed + metadata capture
└── tests/                     # 708 tests, 83% coverage
```

### Design Decisions

- **Serve/Analyze separation**: Serving engines (MLX-LM, vLLM) don't need to provide hidden states. Analysis always uses Transformers for hidden state access.
- **Backend adapter pattern**: `ServingBackend` ABC with `generate()`, `health()`, `shutdown()`. Auto-selection based on environment (Apple Silicon -> MLX, CUDA -> vLLM, fallback -> Transformers).
- **Pure math DTR core**: `analysis/dtr.py` uses only numpy/scipy, framework-agnostic.
- **Immutable data**: All reports and scores use frozen dataclasses.

## Execution Profiles

| Profile | Model | n | max_tokens | Use Case |
|---------|-------|---|------------|----------|
| `smoke-cpu` | sshleifer/tiny-gpt2 | 2 | 32 | CI, unit tests |
| `smoke-mlx` | sshleifer/tiny-gpt2 | 2 | 32 | Apple Silicon validation |
| `portable-research` | Qwen/Qwen2.5-7B-Instruct | 8 | 512 | Local research |
| `paper-research` | (user-specified) | 48 | 8192 | Paper reproduction (GPU) |

## Configuration

All settings can be overridden via environment variables or `.env` file:

```bash
BASE_MODEL_ID=Qwen/Qwen2.5-7B-Instruct
SERVE_BACKEND=auto          # auto|mlx-lm|vllm|vllm-cpu|transformers
ANALYZER_DEVICE=auto        # auto|cpu|mps|cuda
DTR_GAMMA=0.5               # Settling threshold
DTR_RHO=0.85                # Deep-thinking ratio threshold
DTR_DISTANCE=jsd            # jsd|kl|cosine
TEMPERATURE=0.6
SEED=42
```

See `.env.example` for all available options.

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
make test          # Unit tests only
make test-all      # All tests (unit + integration + e2e)

# Lint
make lint          # ruff check

# Coverage
make test-cov      # Run with coverage report
```

### Test Structure

- **Unit tests** (708): Pure logic, mocked dependencies
- **Integration tests** (7): tiny-gpt2 hidden state extraction
- **E2E tests** (13): Full CLI pipeline via subprocess

## Key Assumptions

| # | Assumption | Rationale |
|---|-----------|-----------|
| 1 | JSD uses natural log (base e) | Shannon entropy standard; JSD range [0, ln(2)] |
| 2 | Paper pseudocode `ceil((1-rho)*L)` is a typo; correct is `ceil(rho*L)` | Matches reported DTR values of 13-19% |
| 3 | DTR values are not comparable across different models | Paper reports per-model results separately |

## Backend Support Matrix

| Environment | Serving | Analysis |
|-------------|---------|----------|
| Apple Silicon (M1/M2/M3) | MLX-LM (1st), Transformers (fallback) | Transformers (MPS/CPU) |
| CUDA GPU | vLLM (1st), Transformers (fallback) | Transformers (CUDA) |
| CPU-only | Transformers | Transformers (CPU) |

## References

- Paper: [Think Deep, Not Just Long](https://arxiv.org/abs/2602.13517) (arXiv:2602.13517)
- Authors: Google Research, 2026

## License

MIT
