# Buddy: notes for coding agents

Buddy is a personal tool for practising system design interviews and Toastmasters speeches with a local voice agent on an Apple Silicon Mac. Read `README.md` for setup, the models and the test layout.

## Checks

- After any change run `scripts/check.sh` (Python) and `scripts/check_web.sh` (web). Both must pass, including their coverage floors.
- After UI changes also run `scripts/check_e2e.sh` (Playwright, about 4 minutes, fake models).
- Do not run the checks while a real-model session is running: memory pressure has crashed the server before.

## Code

- Keep code simple: small focused functions, early returns, no unnecessary comments or docstrings. Prefer editing existing files to adding new ones.
- No Python file under `voice_agent/` may exceed 400 lines.
- Tests live in `tests/unit` (pure logic, fakes), `tests/integration` (real FastAPI app, WebSocket, cross-process), `tests/hardware` (real models), `web/app/tests` (Vitest) and `web/app/e2e` (Playwright). Pytest markers come from the folder.
- Changing a persona's voice or speed needs a new preview WAV in `voice_agent/assets/voice_previews/`.

## Running

- Fake models, no GPU: `VOICE_AGENT_DATA_DIR=<temp dir> uv run python -m voice_agent --fake-models --port <port>`.
- Never point a test or fake server at `~/.voice-agent`, and do not change anything in it without asking: it holds the owner's real sessions.
- Python changes need a server restart. Web changes need `scripts/check_web.sh` (it rebuilds `web/app/dist`) and a page reload.

## UI

- Keep the illustrated Neutral, Strict and Encouraging persona avatars and the Buddy logo in any redesign.
- In Toastmasters mode the persona picker stays hidden; the evaluator is always neutral.
- Target WCAG 2.2 AA in light and dark themes, with controls at least 24 px.

## Security

- Never put secrets, keys, tokens, passwords or personal data in code, tests, fixtures or logs. Secrets live in `.env`, which stays untracked.
- `scripts/check.sh` scans the working tree and git history with gitleaks; fix any finding before committing, never silence it without asking the owner.
- Keep the server bound to 127.0.0.1. Every new route and WebSocket keeps the Host, Origin and session-cookie checks in `voice_agent/http/middleware.py`.
- Resolve every path built from request data and confirm it stays inside the data dir before reading or writing.
- No `shell=True`, `eval`, `exec`, `pickle` or `yaml.load` on untrusted input, no SQL built from strings, and use `secrets` for anything security-related, never `random`.
- Do not log transcripts, audio, image contents or the session token.
- Keep ruff's security rules (`S`) clean; per-file ignores need a reason the owner agrees with.
- `scripts/check_web.sh` fails on high or critical npm advisories; upgrade the dependency rather than ignoring it.
- When a change touches networking, file handling, auth or dependencies, update `docs/security-checklist.md`.

## Git

- Ask the owner before every commit and push.
- Never commit `.env` or `bench/results/turns-*.jsonl`. Check `git diff --cached` for secrets and personal data before every commit.

## Skills

Project skills are in `.claude/skills/`:

- `ui-ux-pro-max`: design and accessibility guidance for UI work (MIT, from nextlevelbuilder/ui-ux-pro-max-skill).
- `grill-batch`: use it whenever the owner asks to be grilled on a plan.
- `wayfinder`: plan work too big for one session as decision tickets.
