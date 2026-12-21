#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

cd web/app
npm ci
npm audit --audit-level=high
npx tsc --noEmit
npx vitest run --coverage
npm run build
