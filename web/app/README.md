# Buddy Web Client

Local React + TypeScript browser UI served by the Python FastAPI server on `http://127.0.0.1:8765/`.

## Build

```bash
cd web/app
npm ci
npm run build
```

This writes the static bundle to `web/app/dist/`, which the Python server serves automatically at `/`.

## Run in fake-models mode (no ML models loaded)

From the repo root:

```bash
uv run python -m voice_agent --fake-models
```

Or with the environment variable:

```bash
VOICE_AGENT_FAKE_MODELS=1 uv run python -m voice_agent
```

Then open `http://127.0.0.1:8765/` in your browser. Use a real microphone to test VAD, partial/final transcripts, 24 kHz tone replies, barge-in, pause/resume, and end session.

## Run with real local models

Turn off Low Power Mode while plugged in (`sudo pmset -c lowpowermode 0`), ensure the local Hugging Face caches are populated, and start the server from the repo root:

```bash
uv run python -m voice_agent
```

Wait until `/health` reports `ready` (after the 16k KV warm-up), then open `http://127.0.0.1:8765/`.

## Session storage & REST API

Sessions are saved on local disk under `VOICE_AGENT_DATA_DIR` (default `~/.voice-agent`) in `sessions/<id>/session.json`, `workspace.json`, and optional `diagram.png`. All `/api/*` endpoints run behind the local Host/Origin/`va_session` cookie middleware (`PUT` and `DELETE` require both an allowlisted `Origin` and a valid `va_session` cookie).

| Method & Path | Response | Notes |
| :--- | :--- | :--- |
| `GET /api/sessions?mode=system_design\|toastmasters` | `200` JSON array | Newest-first summaries (`mode` optional). |
| `GET /api/sessions/{id}` | `200` JSON / `404` | Full `session.json` + `notes`, `diagram`, `has_diagram_png`, `diagram_analysis`. |
| `PUT /api/sessions/{id}/workspace` | `204` / `404` / `413` | Body `{notes, diagram, diagram_png?}` (8 MB max body; optional base64 PNG `<= 6 MB`). |
| `GET /api/sessions/{id}/diagram.png` | `200` `image/png` / `404` | Saved diagram snapshot exported at End session. |
| `DELETE /api/sessions/{id}` | `204` / `409` / `404` | Deletes session directory; `409` if that session is currently live. |

## Mock API mode (for UI previews/tests)

By default the client uses `HttpApi` against the local server. To switch the browser UI to canned sample data (`MockApi`), run in DevTools Console and reload:

```js
localStorage.setItem("va.api", "mock");
```

Remove it with `localStorage.removeItem("va.api")` to return to real server sessions.

## Source layout

- `src/pages/`: one page per route (Home, Live and Review for each mode, Review list), kept thin.
- `src/hooks/`: page state and side effects (`useHomeData`, `useHomeTopic`, `useLiveSession`, `useReviewSession`, `useSessionJob`, `useToast`, ...).
- `src/components/`: shared components, including `Select` (accessible dropdown used instead of native `<select>`); `components/{home,live,review}/` hold the pieces of each page.
- `src/protocol/`: WebSocket session client and message types. `src/api/`: `HttpApi` and `MockApi`. `src/audio/`: capture, playback and chimes.
- `tests/`: Vitest component and hook tests. `e2e/`: Playwright flows.

## Check scripts

From the repo root:

```bash
scripts/check_web.sh
scripts/check.sh
scripts/check_e2e.sh
```

`check_e2e.sh` builds the app, starts a fake-models server on port 8872 (override with `E2E_PORT`) with a throwaway data folder, and drives it in Chromium with the fake microphone fed from `bench/fixtures/fillers-synthetic.wav`. It checks every page's buttons, runs axe in light and dark mode, and flags controls under 24 px. Pass Playwright options through, for example `scripts/check_e2e.sh e2e/1-home.e2e.ts`.
