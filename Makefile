.PHONY: install test lint fmt clean

install:
	pip install uv
	uv pip install -e ".[dev]"

test:
	uv run pytest -q tests/

lint:
	uv run ruff check cairn tests scripts

fmt:
	uv run ruff check --fix cairn tests scripts
	uv run black cairn tests scripts

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null; true
