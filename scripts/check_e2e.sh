#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../web/app"
unset VIRTUAL_ENV

npx playwright install chromium
npm run e2e -- "$@"
