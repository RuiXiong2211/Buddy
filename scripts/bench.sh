#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV

suite="${1:?usage: scripts/bench.sh <suite> [args...]}"
shift

uv run python -m voice_agent.ops.power

pg_bin=/opt/homebrew/opt/postgresql@17/bin
pg_data=/opt/homebrew/var/postgresql@17
if ! "$pg_bin/pg_isready" -q -h 127.0.0.1 -p 5432; then
  "$pg_bin/pg_ctl" -D "$pg_data" -w -l "$pg_data/server.log" start >/dev/null
  trap '"$pg_bin/pg_ctl" -D "$pg_data" -m fast stop >/dev/null' EXIT
fi

uv run python -m "bench.${suite}" "$@"
