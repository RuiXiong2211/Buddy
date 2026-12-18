#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "usage: restore_session.sh <archive> <session-id>" >&2
    exit 64
fi
archive="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV
exec uv run --no-sync python -m voice_agent.ops.backup restore "$archive" "$2"
