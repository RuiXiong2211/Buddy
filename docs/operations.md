# Operations

## About

Buddy is a personal tool for practising system design interviews and Toastmasters speeches with a voice agent that runs fully on this Mac: speech in, speech out, local models, no cloud. Each turn goes through a local cascade: voice activity detection, streaming speech-to-text, a final speech-to-text pass, a language model, then text-to-speech. It is a single-user app with no accounts.

Local single-user app. Everything below runs as your own user; nothing needs sudo.

## Service (launchd)

The server runs as a user LaunchAgent, label `com.voice-agent.server`. It is not started at login (`RunAtLoad` false). It is restarted only after a crash or a non-zero exit (`KeepAlive` `SuccessfulExit` false), at most once every 10 s.

```
scripts/service.sh install            # writes ~/Library/LaunchAgents/com.voice-agent.server.plist, does not load it
scripts/service.sh start              # bootstrap + kickstart
scripts/service.sh status             # state, pid, last exit code, run count
scripts/service.sh logs               # tail -f both log files
scripts/service.sh stop               # bootout: stops it and unloads it, no restart
scripts/service.sh uninstall          # stop + remove the plist
scripts/service.sh --port 8801 install    # other port (default 8766)
scripts/service.sh --print install        # print the rendered plist, touch nothing
```

The plist runs `uv run --no-sync python -m voice_agent --port 8766` from the repo, with `HF_HUB_OFFLINE=1`. `--no-sync` means the environment is never touched at start; run `uv sync` yourself after changing dependencies. The uv path is resolved when you run `install`; reinstall if uv moves. To start the service without loading models at boot, pass `--start-unloaded` or set `VOICE_AGENT_START_UNLOADED=1` in the plist environment, then load from the UI when needed.

Open the app at `http://127.0.0.1:8766/`. The session cookie token is regenerated on every server start, so tabs opened before a restart get 403 on `/api` until reloaded.

## Model residency and idle unload

When loaded, the live stack keeps ~22 GB of GPU memory resident (Qwen3.6-35B ~19.5 GB, Qwen3-ASR, Nemotron, Kokoro, Silero, and the 16k warm KV cache). Cold loading takes ~40–60 s.

- **Idle unload**: after `idle_unload_s` seconds of inactivity (no active/connecting/grace WebSocket session, no analysis/scoring/image-review job running or queued, and no chat/topic/preview request in flight), the server unloads the live model bundle, stops the GPU worker, runs GC, and clears the MLX cache. Default is `900` s (15 min); `0` disables idle unload.
- **Configuration**:
  - `VOICE_AGENT_IDLE_UNLOAD_S`: default idle unload timeout in seconds (default `900`, `0` disables).
  - `VOICE_AGENT_START_UNLOADED=1` or `--start-unloaded`: start the server fast with no models resident (default stays loaded at start).
  - `${VOICE_AGENT_DATA_DIR:-~/.voice-agent}/settings.json`: persisted UI setting (`idle_unload_s`: `0`, `300`, `900`, `1800`, or `3600`, mode `0600`), which overrides `VOICE_AGENT_IDLE_UNLOAD_S`.
- **UI controls**: the TopBar shows a compact Models chip (Loaded / Unloaded / Loading… / Unloading…, idle countdown, and Load / Unload button; Unload is disabled while a session or job is active). The Home page shows a banner with a Load button when unloaded and an "Unload after idle" selector in the "Before you start" panel.
- **HTTP endpoints** (all `/api/models*` routes require the session cookie and local origin):
  - `GET /api/models`: current state, `idle_unload_s`, `idle_unload_default_s`, `loaded_at`, `last_activity_at`, `unload_in_s`, `footprint_gb`, `last_error`, `busy_reason`.
  - `POST /api/models/load`: idempotent background load (refuses with `409 insufficient_memory` if available RAM is under 24 GB; pass `{"force": true}` to bypass).
  - `POST /api/models/unload`: unloads live models (refuses with `409 session_active` or `409 job_running` while busy).
  - `PUT /api/models/settings`: body `{"idle_unload_s": 0|300|900|1800|3600}`.
  - `GET /health`: includes `"models": "loaded"|"unloaded"|"loading"|"unloading"` and returns `503` with `reason` `models_unloaded` / `models_loading` / `models_unloading` when not loaded.
- **No silent auto-load**: connecting over `/ws` while unloaded closes with code `4003` (reason `models_unloaded`, `models_loading` or `models_unloading`; `server_warming_up` during startup); REST chat, topic generation, persona preview, and analysis retries return `503` with the same code. Already-queued scoring/analysis jobs wait in `pending` state and run automatically once you click Load.

### Before editing the server

```
scripts/service.sh stop
```

Do not `kill` the process: uvicorn re-raises SIGTERM, so the exit counts as a crash and launchd starts it again. `stop` unloads the job, so edits, `scripts/check.sh` and ad-hoc servers (use another port, for example `--fake-models --port 8801` with `VOICE_AGENT_DATA_DIR` set to a temp dir) cannot collide with it. Run `start` when done. Stopping waits up to 20 s for the graceful shutdown before launchd sends SIGKILL.

## Where things are

| What | Where |
| --- | --- |
| Server stdout and stderr (Python logging goes to stderr) | `~/Library/Logs/voice-agent/server.out.log`, `server.err.log` |
| Backup job output | `~/Library/Logs/voice-agent/backup.out.log`, `backup.err.log` |
| Sessions | `~/.voice-agent/sessions/<id>/` (override with `VOICE_AGENT_DATA_DIR`) |
| Transcript search index | `~/.voice-agent/index.sqlite` (SQLite FTS5, WAL mode; rebuild with `uv run python -m voice_agent.search.rebuild`) |
| Backups | `~/.voice-agent/backups/sessions-YYYYMMDD-HHMMSS.tar.zst` (`.tar.gz` when zstd is missing) |
| Per-turn latency log | `bench/results/turns-<timestamp>.jsonl` in the repo, one file per server start (`--latency-log PATH` overrides) |

The launchd logs are not rotated. Empty a file with `: > ~/Library/Logs/voice-agent/server.err.log` when it gets large.

## Reading the per-turn latency log

One JSON object per turn. All `*_ms` fields are durations in milliseconds, `null` when a stage did not happen (an interrupted turn, for example).

| Field | Meaning |
| --- | --- |
| `end_of_speech_to_first_audio_ms` | the number that matters: you stop talking until the first audio frame is sent |
| `stt_final_ms` | end of speech until the final transcript |
| `llm_ttft_ms` | final transcript until the first LLM token |
| `first_clause_ms` | first token until the first speakable clause |
| `tts_first_chunk_ms` | first clause until the first TTS audio |
| `audio_send_ms` | first TTS audio until it was written to the socket |
| `opening` | true for the agent's opening turn (no user speech, so no end-of-speech time) |
| `status` | how the turn ended |

```
jq -r 'select(.opening == false and .end_of_speech_to_first_audio_ms != null) | .end_of_speech_to_first_audio_ms' bench/results/turns-*.jsonl | sort -n | awk '{a[NR]=$1} END {print "n="NR, "p50="a[int(NR*0.5)+1], "p95="a[int(NR*0.95)+1]}'
```

## Backups and restore

`scripts/service.sh install-backup` installs `com.voice-agent.backup`, which runs `scripts/backup_sessions.sh` every day at 03:30 (a run missed while the Mac slept happens on wake). `scripts/service.sh uninstall-backup` removes it. Run `scripts/backup_sessions.sh` by hand any time.

- Archives only `sessions/`, never the backups themselves; half-written `*.tmp` files are skipped, every real file is written atomically so the snapshot of each file is consistent.
- Writes to a temp file and renames it, so a crashed run leaves no partial archive.
- Keeps the newest 14 archives that match the `sessions-YYYYMMDD-HHMMSS.tar.*` pattern; deletes nothing else.
- Refuses to run, exit code 2 and a message on stderr, when the disk has under 2 GB free.
- Prints one line: `backup ok: <path> sessions=N bytes=B pruned=P`.

Restore one session:

```
zstd -dc ~/.voice-agent/backups/sessions-20261211-033000.tar.zst | tar -t | grep session.json   # find ids
scripts/restore_session.sh ~/.voice-agent/backups/sessions-20261211-033000.tar.zst 20261210T100000Z-abc123
```

It extracts only that session, and only when the id does not exist in the data dir (exit code 2 otherwise). To replace a session, move the existing directory away yourself first. Backups sit on the same disk as the sessions: they protect against deletion and corruption, not against losing the Mac.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | clean shutdown; launchd does not restart |
| 75 | GPU stall: one GPU job ran longer than `VOICE_AGENT_GPU_STALL_S` (default 20 s, or its per-job limit such as `qwen_asr.transcribe` scaled up to 120 s) without completing or heartbeating within `VOICE_AGENT_GPU_STALL_GRACE_S` (default 10 s). Both `CRITICAL` lines log job label, priority, elapsed time, queue depth, and the `gpu-worker` stack trace. |
| 76 | GPU out of memory (`MemoryError` or an MLX allocation failure) inside a GPU job of the live stack (clears MLX cache on the worker thread before exiting) |
| 3 | uvicorn startup failure, for example the lifespan (model load) raised |
| 1 | other startup failures such as a port already in use (not verified) |
| 143, 137 | killed by SIGTERM or SIGKILL (a plain `kill`, or `stop` that outlived the 20 s timeout) |

launchd restarts the server after every non-zero exit, 10 s apart. If the models cannot load at all, that is a restart loop where each cycle spends the model load time; `scripts/service.sh status` shows the run count and last exit code, and `stop` breaks the loop. The stall watchdog applies to live-stack GPU work only and does not call `mx.clear_cache()` from the watchdog thread. Model loads, the live warm-ups (LLM 16k and Qwen3-ASR 0.5 s), and the long chat and vision jobs are exempt. Set `VOICE_AGENT_GPU_STALL_S=0` to disable the stall watchdog, or `VOICE_AGENT_GPU_STALL_GRACE_S` to adjust the grace window. Non-empty sessions interrupted by a crash or exit 75 recover as `paused` (resumable) on restart. The vision analysis runs on its own worker with no watchdog; an out-of-memory error there fails the analysis and does not exit.

## Soak test (opt-in)

```
uv run python scripts/soak.py --minutes 60                       # real models, port 8801, 60 min
uv run python scripts/soak.py --fake-models --pace 0 --minutes 3 --window-s 30   # dry run
```

It starts its own server (never on 8766) with a temp data dir under `bench/results/soak-<stamp>/`, drives back-to-back sessions over the websocket, and reads the server's own samples (`VOICE_AGENT_STATS_JSONL`, every 10 s: RSS, MLX active and peak, swap, open fds, event-loop lag). It exits 1 when memory (RSS or MLX active) grew more than `--max-growth-mb` (512) between the first and last window (`--window-s`, 600), when turn latency p95 passes `--max-p95-ms` (2000), or when any websocket error code other than `low_power_mode` (add more with `--allow-error`) or a client exception shows up. Stop the launchd service first when running real models: the live stack and a second copy do not fit in memory together.
