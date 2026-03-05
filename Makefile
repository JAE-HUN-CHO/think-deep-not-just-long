.PHONY: install install-mlx install-vllm test test-unit test-integration test-e2e test-all lint typecheck fmt clean doctor

install:
	pip install -e ".[dev]"

install-mlx:
	pip install -e ".[dev,mlx]"

install-vllm:
	pip install -e ".[dev,vllm]"

test:
	pytest tests/unit/ -v --tb=short

test-unit:
	pytest tests/unit/ -v --tb=short

test-integration:
	pytest tests/integration/ -v --tb=short

test-e2e:
	pytest tests/e2e/ -v --tb=short

test-all:
	pytest tests/ -v --tb=short --cov=think_deep --cov-report=term-missing

lint:
	ruff check src/ tests/

typecheck:
	mypy src/think_deep/

fmt:
	ruff format src/ tests/
	ruff check --fix src/ tests/

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +

doctor:
	think-deep doctor
