# Everything runs through uv. `make setup` is the only step a fresh clone needs.
.PHONY: setup test lint run

setup:
	uv sync

# One test file at a time, so each chapter's tests see only that chapter's modules.
test:
	@for t in tests/test_*.py; do uv run pytest -q $$t || exit 1; done

lint:
	uv run ruff check .

# Runs every chapter. To run one:  bash 02-kv-cache/run.sh
run:
	@for script in [0-9][0-9]-*/run.sh; do bash $$script || exit 1; done
