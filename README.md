# Buddy

**Practise system design interviews out loud with an AI interviewer that runs entirely on your Mac.** It listens, asks follow-up questions, lets you interrupt, and scores you at the end. No cloud and no accounts, and once the models are downloaded it works offline.

![Buddy demo: the interviewer asks a question, live captions follow the spoken answer, the candidate interrupts and draws a diagram, then the score](docs/media/buddy-demo.gif)

*Sped up.*

**Watch with sound (95 seconds, real models, scripted candidate voice, some parts cut):**

https://github.com/user-attachments/assets/cdbf74ad-3e8b-470a-8a39-33342647c878

## What it does

- **Runs a real interview.** The interviewer works through requirements, API, high-level design and deep dives, asking one question at a time. Choose a Neutral, Strict or Encouraging style.
- **Replies in about 2 seconds** in the recorded demo, from the end of your answer to the start of its voice.
- **Lets you interrupt.** Start talking and it stops to listen.
- **Scores you on six areas**, with quotes from the session and three drills for next time.
- **Coaches you afterwards.** Ask about your transcript, notes and diagram.
- **Evaluates Toastmasters speeches too**, listening until you finish before it responds.

## How it works

```mermaid
flowchart LR
    Mic([Your voice]) --> VAD[Silero VAD<br/>detects speech]
    VAD --> Live[Nemotron 0.6B<br/>live captions]
    VAD --> Final[Qwen3-ASR 1.7B<br/>final transcript]
    Final --> LLM[Qwen3.6 35B<br/>interviewer]
    LLM --> TTS[Kokoro 82M<br/>speech]
    TTS --> Out([Buddy's voice])
    VAD -. interrupts .-> TTS
```

The main design choices, each measured on an M5 Pro with 48 GB before it was accepted:

| Choice | Why | Record |
| :--- | :--- | :--- |
| Two speech-to-text models | A small streaming model keeps captions live; a larger one writes the final transcript the interviewer reads | [DR-002](docs/decisions/DR-002-stt-streaming-and-timing.md) |
| Qwen3.6 35B (4-bit) as the interviewer | About 86 tokens a second, and ready again about 53 ms after an interruption with a 16k-token conversation | [DR-001](docs/decisions/DR-001-llm.md) |
| Speech and language models share one GPU worker | They can take turns without gaps in the voice: making each clause delays the interviewer's text by about 136 ms (median) but gives about 3 seconds of audio | [DR-003](docs/decisions/DR-003-tts-runtime.md) |
| 200 ms of sustained speech before an interruption counts | No false interruptions in an 11-minute test through laptop speakers (one room, one volume, Chrome) | [DR-004](docs/decisions/DR-004-echo-guard.md) |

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
