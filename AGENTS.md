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

## Git

- Ask the owner before every commit and push.
- Never commit `.env` or `bench/results/turns-*.jsonl`.

## Skills

Project skills are in `.claude/skills/`:

- `ui-ux-pro-max`: design and accessibility guidance for UI work (MIT, from nextlevelbuilder/ui-ux-pro-max-skill).
- `grill-batch`: use it whenever the owner asks to be grilled on a plan.
- `wayfinder`: plan work too big for one session as decision tickets.
