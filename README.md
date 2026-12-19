# Buddy

Buddy is a personal experiment in building voice agents that run fully on this Mac: speech in, speech out, local models, no cloud. Each turn goes through a local cascade: voice activity detection, streaming speech-to-text, a final speech-to-text pass, a language model, then text-to-speech. It is a single-user, test-grade app with no accounts, not a production service.

- Run: `uv run python -m voice_agent` (the Python package keeps its internal name `voice_agent`), then open `http://127.0.0.1:8765/` (change it with `--port`).
- Checks: `scripts/check.sh` (Python lint, types, unit and integration tests with coverage) and `scripts/check_web.sh` (web types, component tests with coverage, build). `scripts/check_e2e.sh` runs the browser end-to-end suite (about 15 minutes, fake models).
- Tests: `tests/unit` (pure logic and fakes), `tests/integration` (the real FastAPI app, WebSocket and cross-process runs with fake models), `tests/hardware` (real models, run with `uv run pytest -m hardware --run-hardware`), `web/app/tests` (Vitest) and `web/app/e2e` (Playwright).
- Running it as a service, logs and backups: `docs/operations.md`. Security review: `docs/security-checklist.md`.
- Web client: `web/app/README.md`.
