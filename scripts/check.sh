#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV

uv run ruff format --check .
uv run ruff check .
uv run pyright
node --test web/tests/
uv run pytest -m "not hardware" --cov --cov-report=term
