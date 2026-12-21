#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV

command -v gitleaks >/dev/null || { echo "check: gitleaks is missing. Install it with: brew install gitleaks" >&2; exit 1; }
tree=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$tree"' EXIT
git ls-files -co --exclude-standard | cpio -pdm --quiet "$tree"
gitleaks dir "$tree" --redact --no-banner --log-level warn
gitleaks git . --redact --no-banner --log-level warn

uv run ruff format --check .
uv run ruff check .
uv run pyright
node --test web/tests/
uv run pytest -m "not hardware" --cov --cov-report=term
