# Buddy

![Buddy demo: the interviewer asks a question, live captions follow the spoken answer, the interviewer follows up, then the scorecard](docs/media/buddy-demo.gif)

*Conversation sped up 4x.*

Full demo with sound (3 minutes, real models): a system design interview on a URL shortener, then the scorecard, transcript and coach chat.

https://github.com/user-attachments/assets/7c5008d8-9602-47b4-be4d-6dcb9e45e362

Buddy is a personal tool for practising system design interviews and Toastmasters speeches with a voice agent that runs fully on this Mac: speech in, speech out, local models, no cloud. Each turn goes through a local cascade: voice activity detection, streaming speech-to-text, a final speech-to-text pass, a language model, then text-to-speech. It is a single-user app with no accounts.

## Requirements

- A Mac with Apple Silicon. The models run on MLX, which does not support Intel Macs, Windows or Linux.
- Memory: 32 GB minimum, 48 GB recommended. Loading the models needs 24 GB free, and they hold about 22 GB while loaded. Developed and tested on a MacBook Pro (M5 Pro, 48 GB).
- Disk: about 24 GB for the models, plus room for session recordings.
- [Homebrew](https://brew.sh) packages: `uv`, `ffmpeg` and `node`.
- Chrome or another Chromium browser (the only browsers tested).
- On a laptop, keep Low Power Mode off while plugged in.

## Setup

```bash
git clone https://github.com/RuiXiong2211/Buddy.git
cd Buddy
scripts/setup.sh
uv run python -m voice_agent
```

`scripts/setup.sh` checks the machine, installs the Python and web dependencies, builds the web app and downloads the four models (about 24 GB) from Hugging Face. It is safe to run again: models already downloaded are skipped. After that Buddy runs fully offline.

The server prints its address, `http://127.0.0.1:8765/` by default (change it with `--port`). The first start takes about a minute while the models load. The Python package keeps its internal name, `voice_agent`.

## Development

- Checks: `scripts/check.sh` (secret scan with gitleaks, Python lint including security rules, types, unit and integration tests with coverage) and `scripts/check_web.sh` (dependency audit, web types, component tests with coverage, build). Install gitleaks with `brew install gitleaks`. `scripts/check_e2e.sh` runs the browser end-to-end suite (about 4 minutes, fake models).
- Tests: `tests/unit` (pure logic and fakes), `tests/integration` (the real FastAPI app, WebSocket and cross-process runs with fake models), `tests/hardware` (real models, run with `uv run pytest -m hardware --run-hardware`), `web/app/tests` (Vitest) and `web/app/e2e` (Playwright).
- Running it as a service, logs and backups: `docs/operations.md`. Security review: `docs/security-checklist.md`.
- Web client: `web/app/README.md`.
- Coding agents: `AGENTS.md` (Claude Code reads it through `CLAUDE.md`), with project skills in `.claude/skills/`.

## Models

All models run locally on Apple Silicon through MLX (Silero runs on the CPU), loaded offline from the Hugging Face cache. Together they hold about 22 GB of memory when loaded, and they unload after an idle timeout.

| Role | Model |
| :--- | :--- |
| Voice activity detection | Silero VAD v5 (ONNX, CPU) |
| Live captions (streaming speech-to-text) | `mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit` |
| Final transcript (speech-to-text) | `mlx-community/Qwen3-ASR-1.7B-8bit` |
| Interviewer, evaluator, scorecard, chat and image review | `mlx-community/Qwen3.6-35B-A3B-4bit` (`mlx-lm`, and `mlx-vlm` for images) |
| Speech (text-to-speech) | `mlx-community/Kokoro-82M-bf16`, voices `af_heart` (Neutral), `bm_george` (Strict), `bf_emma` (Encouraging) |
