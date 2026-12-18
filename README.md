# Buddy

Buddy is a personal experiment in building voice agents that run fully on this Mac: speech in, speech out, local models, no cloud. Each turn goes through a local cascade: voice activity detection, streaming speech-to-text, a final speech-to-text pass, a language model, then text-to-speech. It is a single-user, test-grade app with no accounts, not a production service.

- Run: `uv run python -m voice_agent` (the Python package keeps its internal name `voice_agent`), then open `http://127.0.0.1:8765/` (change it with `--port`).
- Checks: `scripts/check.sh` and `scripts/check_web.sh`.
- Running it as a service, logs and backups: `docs/operations.md`. Security review: `docs/security-checklist.md`.
- Web client: `web/app/README.md`.
