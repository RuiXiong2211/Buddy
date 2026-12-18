# DR-002: STT streaming and timing source

Status: ACCEPTED on interim evidence (2026-12-10). The planned scripted 60 s human filler recording was never made; DR-002 was accepted at the user's instruction ("we have enough benchmarking") based on a 53 s synthetic TTS clip, a 3-minute podcast excerpt, and one 66 s free-speech clip of the user's voice without ground truth. Decision: two-engine STT stack (Nemotron 3.5 ASR streaming 0.6B for live partials, turn detection, barge-in, and monotonic word timings + Qwen3-ASR-1.7B for final per-utterance transcripts); Parakeet-TDT offline demoted to fallback; Parakeet streaming excluded; Whisper DTW (plan V7) dropped from v1.

> **2026-12-12 implementation note:** PostgreSQL referenced below was later replaced by the on-disk session store + SQLite FTS5. Full-stack memory with Qwen3.6 + Qwen3-ASR + Nemotron + Kokoro + Silero (`STT-3`) has still not been measured on a quiet machine.

## Question

Does Parakeet-TDT-0.6B-v2 on `parakeet-mlx` give streaming partials, a fast final decode, monotonic word timings and enough "um"/"uh" recall to be the authoritative timing and filler source for `toastmasters`? Or must Phase 1 and Phase 5 build the whisper.cpp DTW alignment pass (plan V7, design section 3)?

This record decides whether Whisper is built (V7) and which fallback applies if streaming partials are unusable.

Added 2026-12-10: Parakeet streaming turned out to be the weak part, so the question also covers which streaming engine the live loop uses (Parakeet or NVIDIA Nemotron 3.5 streaming, option 5).

## Options

1. **Parakeet only** (`timing_source = 'parakeet_tdt'`). Parakeet is authoritative for word timings and filler counts. No Whisper dependency.
2. **Parakeet plus whisper.cpp DTW post-speech pass** (`timing_source = 'whisper_dtw_fallback'`). `ggml-large-v3-turbo-q8_0`, `--dtw`, prompt `"Um, uh, er, like, you know..."`. Whisper is authoritative for timings and fillers; Parakeet text stays the live transcript.
3. **`vad_degraded`**: word count plus Silero silence spans. Always built; the last resort.
4. For streaming: if `parakeet-mlx` partials are unusable, use periodic re-decode of the open utterance (plan fallback).

5. **Nemotron 3.5 streaming** (`mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit`, cache-aware FastConformer RNN-T, 40 locales used with `en-US`, about 720 MB, in the installed `mlx-audio`). Streaming-native, `transcription_delay_ms` of 80, 320, 560 or 1120. Provides live partials, turn detection, barge-in, and monotonic token timings (`timing_source = 'nemotron_stream'`).
6. **Two-engine stack: Nemotron 3.5 streaming + Qwen3-ASR-1.7B final decode** (`mlx-community/Qwen3-ASR-1.7B-8bit`, about 2 GB weights, in `mlx-audio`, `model.generate(clip, language="English", hotwords=[...])`). Nemotron handles live streaming partials and word timings; on VAD end-of-speech, Qwen3-ASR runs once per finalized utterance with a per-mode `hotwords` glossary to produce the committed transcript for the LLM, Postgres, and normalized filler counting. Parakeet-TDT-0.6B-v2 offline (`model.transcribe`) is demoted to a fast offline fallback if Qwen3-ASR misses memory or latency budgets. Whisper DTW is dropped.

Streaming right context is a tunable for Parakeet (`--right-context`, encoder frames of 80 ms, default 16).

## Environment

Measured on 2026-12-10 on one machine: MacBook Pro, Apple M5 Pro, 48 GB unified memory, AC power, Low Power Mode off, macOS 27.0.1 (Build 26A434; Darwin 27.0.0), Python 3.12.10, `mlx` 0.32.5, `mlx-audio` 0.6.10, `parakeet-mlx` 0.8.0 (as pinned in `uv.lock`). Full stamps are in each result JSON. Models tested: `mlx-community/parakeet-tdt-0.6b-v2`, `mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit`, and `mlx-community/Qwen3-ASR-1.7B-8bit`.

## Measurements

### Interim (2026-12-10), decision basis (scripted human clip skipped)

All numbers below were measured on 2026-12-10 on one machine (MacBook Pro, Apple M5 Pro, 48 GB, AC power). These runs used `bench/fixtures/fillers-synthetic.wav` (53 s, Kokoro `af_heart` reading `bench/filler_script.md` with fillers spoken as ", um," and ", uh,"), the first 3 minutes of the podcast, and one 66 s free-speech clip of the user's voice without ground truth. A TTS "um" is clean and evenly spaced, unlike a human one, so filler accuracy on real human speech remains unverified. Raw JSON: `bench/results/filler-<timestamp>.json`; podcast comparison: `bench/results/stt-podcast-compare-20261210.md`.

Synthetic clip, streaming final words, reference has 10 um/uh (5 um, 5 uh):

| Engine and setting | Result file | um/uh recall | Words matched of 163 | Timings monotonic | Finalize p50 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Parakeet, 160 ms chunks, right context 16 (3 repeats) | `filler-20261209T235803+0800` | 0.0 | 22 | no | 98 ms |
| Parakeet, 160 ms chunks, right context 64 (1 repeat) | `filler-20261210T001423+0800` | 0.0 | 31 | no | 294 ms |
| Parakeet, 1,000 ms chunks, right context 16 (1 repeat) | `filler-20261210T092623+0800` | 0.6 | 120 | no | 96 ms |
| Nemotron, 320 ms delay (3 repeats) | `filler-20261210T094810+0800` | 0.8 | 153 | yes | 12 ms |
| Nemotron, 560 ms delay (3 repeats) | `filler-20261210T094824+0800` | 0.8 | 153 | yes | 12 ms |

- Parakeet offline on the same clip: um/uh recall 1.0 (10 of 10), 157 of 163 words, monotonic. So the model keeps a clean spoken "um"; its streaming mode is what fails at 160 ms chunks (the text is garbled, e.g. "Let me start the quiet. Re which will out h which"). Raising right context to 64 did not help; 1,000 ms chunks helped but still dropped 4 of 10 and gave non-monotonic timings.
- Nemotron streaming: precision 1.0 (everything it labelled um/uh was right), missed one um and one uh, found all "so", "you know" and "like". Offline Nemotron scored lower (0.6), so use the streaming path. Step latency p50 17 to 19 ms per 160 ms chunk of audio.
- Word errors seen with Nemotron: "rights" for "writes", "Riddies" for "Redis", "increment encounter" for "incrementing counter".

Podcast excerpt (3 min, 619 words in the MERaLiON reference-ish transcript, 13 um/uh, 1 "lah"-type word). MERaLiON is not ground truth; "agree" is word overlap with it:

| Engine | Agree | um/uh found | "lah"-type |
| :--- | :--- | :--- | :--- |
| Parakeet offline | 0.879 | 0 | 0 |
| Parakeet streaming, 160 ms | 0.054 | 0 | 0 |
| Parakeet streaming, 1,000 ms | 0.654 | 3 | 0 |
| Nemotron offline | 0.907 | 14 | 1 |
| Nemotron streaming, 320 ms | 0.897 | 13 | 1 |
| Nemotron streaming, 560 ms | 0.911 | 12 | 1 |
| Qwen3-ASR 1.7B (offline) | 0.926 | 3 (by regex) | not measured |

On this clip Parakeet dropped every um/uh while Nemotron kept them and Qwen3-ASR had the highest word overlap (0.926). This is one speaker pair, one episode, no Singlish test.

Technical-term recall (2026-12-10, M5 Pro 48 GB, AC power; a term counts if it appears correctly in the output; term lists chosen by the coordinator, small samples):

| Clip | Parakeet offline | Nemotron streaming 320 | Qwen3-ASR 1.7B |
| :--- | :--- | :--- | :--- |
| Synthetic, 18 terms | 16 of 18 (missed "Redis" -> "readies", "read path" -> "red path") | 13 of 18 | 18 of 18 |
| User's own 66 s voice clip, 11 terms | 11 of 11 | 7 of 11 | 11 of 11 |

- **Qwen3-ASR hotword (glossary) test:** no change on these two clips (already correct); on the 3-minute podcast excerpt it gave 98.9% similarity to the plain run and injected no glossary terms.
- **User's own 66 s clip (free speech, no script, so no recall score):** Parakeet offline kept 5 um/uh; Nemotron streaming 320 kept 5 (one possibly inserted); Qwen3-ASR kept 4 and writes `"ah"` where the others write `"uh"`. Overall transcript agreement vs Parakeet offline: Nemotron 0.925, Qwen3-ASR 0.987. Qwen3-ASR also inserted an odd sentence break once (`"...read times of. Uh, the API."`). Nemotron mis-heard technical words (`"Redis"` -> `"ready"`/`"Riddies"`, `"queries"` -> `"aqueries"`, `"cache"` -> `"cash"`).
- **Speed and memory (measured 2026-12-10, M5 Pro 48 GB, AC power):** Parakeet offline 94-118x real time; Qwen3-ASR 20-37x real time offline (about 1.8 s for 66 s audio); Nemotron streaming steps about 17-19 ms per 160 ms of audio, finalize 12-17 ms. MLX peak while Qwen3-ASR decoded, with Parakeet and Nemotron also loaded: 6.0 to 6.9 GB (Qwen3-ASR itself is probably 4 to 5 GB; not isolated). Model sizes: Nemotron 8-bit about 720 MB; Qwen3-ASR 1.7B 8-bit about 2 GB weights. Per-utterance Qwen3-ASR latency on 5-15 s clips is not measured (estimate 300-500 ms for a 10 s utterance from measured 20-37x speed). Full-stack memory with Qwen3.6 + Kokoro + Silero + Nemotron + Qwen3-ASR all loaded is not measured.

### Final (user recording)

SKIPPED by the user's decision, see Status ("we have enough benchmarking"). Raw JSON format if ever run later: `bench/results/filler-<timestamp>.json`.

What the harness records:

- `streaming.partials` and `streaming.partial_updates`: partial transcripts while the clip is fed in 160 ms chunks, plus `streaming.chunk_latency` (p50, p95, max per chunk).
- `finalize`: p50, p95 and max over repeated runs. Finalize latency is the time to feed `right_context` frames of trailing silence and read the final result, which stands in for the VAD end-of-speech event.
- `streaming` and `offline`: scorer output on the streaming final words and on the non-streaming `transcribe()` words. The gate is evaluated on the streaming final words, which is what the live pipeline produces.
- `timing_monotonic` and `timing_violations` for both decodes.
- `whisper_non_contradiction`, only if a whisper.cpp JSON is supplied.
- With `--engine nemotron --delay-ms 320`, the same fields are produced for Nemotron (chunk latency is per `stream_generate` step; finalize is measured on a live `create_streaming_session`: time from `close()` until the session reports done). The result JSON has `engine` and `delay_ms`.

## Criteria vs measured

Thresholds come from the design (section 2 table, section 3, plan P0 task 7). Measured values below are from Nemotron 3.5 streaming at 320 ms delay (`filler-20261210T094810+0800.json`, 53 s synthetic TTS clip, 2026-12-10, M5 Pro 48 GB, AC power). The scripted 60 s human recording was skipped by user decision.

| Criterion | Threshold | Measured | Verdict |
| :--- | :--- | :--- | :--- |
| "um"/"uh" recall on the 60 s clip | >= 80% (design gate) | 0.8 (8 of 10, Nemotron streaming 320 ms, synthetic TTS clip; human clip skipped) | PASS (interim) |
| Word timings monotonic | zero violations (non-empty) | yes (0 violations, Nemotron streaming 320 ms and 560 ms) | PASS (interim) |
| Streaming partials produced | at least one partial update before the final | yes (127 partial updates at 320 ms; 81 at 560 ms) | PASS (interim) |
| Finalize latency | about 50-100 ms (design, unverified) | 12 ms p50 (12-17 ms range, Nemotron streaming 320 ms) | PASS (interim) |
| Whisper non-contradiction | non-filler word agreement >= 0.9 (proposed here, not in the design) | n/a (Whisper not built) | n/a (Whisper not built) |
| "um"/"uh" precision | reported only, no gate | 1.0 (8 of 8, Nemotron streaming 320 ms, synthetic clip) | n/a |
| "you know" / "like" / "so" recall | reported only, no gate | 1.0 (2 of 2 each, Nemotron streaming 320 ms, synthetic clip) | n/a |

Original design rules (superseded on 2026-12-10 by the two-engine decision below):

- recall >= 80% and monotonic timings: do not build Whisper DTW.
- recall < 80%, or missing/non-monotonic timings: build the Whisper DTW pass.

## Steps the user must follow

**No longer required for v1 (2026-12-10):** DR-002 has been accepted on interim evidence by user decision. The commands below are kept for reference if anyone wants to re-run or verify on a real recording later (for example `scripts/bench.sh filler_run --engine nemotron --delay-ms 320`).

### 1. Record the clip

1. Open `bench/filler_script.md`. Read the text in the `script` block aloud at a natural pace (about 60 seconds). Say each `{braced}` word as a real filler and do not read the braces. Do not add other fillers.
2. Use the laptop's built-in microphone in a quiet room, the same setup you will use for toastmasters.
3. In QuickTime Player choose File > New Audio Recording, record the whole take, then save it (for example `~/Desktop/fillers-60s.m4a`).
4. Convert and place it. The fixture is git-ignored:

   ```bash
   cd ~/Desktop/Projects/voice-agent
   ffmpeg -i ~/Desktop/fillers-60s.m4a -ar 16000 -ac 1 -c:a pcm_s16le bench/fixtures/fillers-60s.wav
   ```

### 2. Run the benchmark

Prerequisites: Parakeet weights downloaded (`mlx-community/parakeet-tdt-0.6b-v2`), `ffmpeg` on PATH, plugged in, Low Power Mode off (`scripts/bench.sh` refuses otherwise).

```bash
scripts/bench.sh filler_run --engine nemotron --delay-ms 320
```

It exits with a clear message if the clip or the model is missing. Optional flags: `--engine parakeet|nemotron`, `--delay-ms 80|320|560|1120` (nemotron), `--right-context 8|16|32` and `--chunk-ms N` (parakeet; use 1000, 160 does not work), `--repeats N`, `--clip PATH`.

### 3. Optional Whisper comparison

Needed for the non-contradiction check. Requires `whisper-cli` from whisper.cpp and the `ggml-large-v3-turbo-q8_0` model (neither is a project dependency):

```bash
whisper-cli -m <path>/ggml-large-v3-turbo-q8_0.bin -f bench/fixtures/fillers-60s.wav \
  -ojf -ml 1 --prompt "Um, uh, er, like, you know..." -of bench/results/fillers-60s-whisper
scripts/bench.sh filler_run --whisper bench/results/fillers-60s-whisper.json
```

### 4. Re-score without re-running models

```bash
jq '.streaming.words' bench/results/filler-<timestamp>.json > /tmp/words.json
uv run python -m bench.filler_score --hyp /tmp/words.json
```

The exit code is 0 only if the recall gate passes and timings are monotonic.

## Decision

**Accepted on interim evidence (2026-12-10)** at the user's instruction ("we have enough benchmarking"), without the scripted 60 s human filler recording.

Use a **two-engine STT stack** through `mlx-audio`, and **drop Whisper DTW (plan V7) from v1**:

1. **Live streaming partials, turn detection, barge-in, and word timings:** **NVIDIA Nemotron 3.5 ASR streaming 0.6B** (`mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit`, about 720 MB, 40-locale build used with `en-US`) via `mlx-audio` (`model.create_streaming_session(transcription_delay_ms=320, language="en-US")`; `model.stream_generate(..., att_context_size=[56, 3])` for monotonic token timings, `timing_source = 'nemotron_stream'`). 320 ms delay is the default (560 ms scored the same 0.8 filler recall and slightly higher 0.911 vs 0.897 podcast agreement). Nemotron text is used only for live partials, timings, and barge-in, never as the transcript sent to the LLM or stored in Postgres.
2. **Final per-utterance transcript (LLM input, stored transcript, and filler counting):** **Qwen3-ASR-1.7B** (`mlx-community/Qwen3-ASR-1.7B-8bit`, about 2 GB weights) via `mlx-audio` (`model.generate(clip, language="English", hotwords=[...])`). Runs once per VAD-finalized utterance (not live-streaming), with a per-mode `hotwords` glossary and a filled-pause normalizer mapping `ah`/`uh`/`er` variants to a canonical filled pause. On commit, `transcript.final` replaces the displayed Nemotron `transcript.partial` in the client if they differ.
3. **Demoted offline fallback:** **Parakeet-TDT-0.6B-v2 offline** (`parakeet-mlx` `model.transcribe`, 94-118x real time offline). Used only if Qwen3-ASR cannot be afforded in memory or per-utterance latency in P1 (plan task STT-3). Parakeet streaming (`transcribe_stream`) is **excluded** (garbled text at 160 ms chunks; non-monotonic timings even at 1,000 ms chunks).
4. **Whisper DTW (plan V7) dropped from v1:** Do not install `pywhispercpp` or build the post-speech Whisper pass. Keep `timing_source = 'vad_degraded'` as the last resort. Re-open Whisper only if real sessions show missed/invented fillers or bad timings. `Qwen3-ForcedAligner-0.6B-8bit` exists in `mlx-audio` as an untested P5 option (plan task STT-4) if Nemotron timings prove inadequate in real toastmasters sessions.

## Consequences

- **No Whisper dependency:** Drop `pywhispercpp`, the 2 GB transient Whisper memory budget, and plan task V7. Plan P5 drops by about 0.5 week (~1.5 weeks), while P1 grows by about 0.5 week (~3 weeks) for two STT engines plus reconciliation (MVP P0-P3 about 9.5 weeks, full v1 unchanged at about 14.5 weeks; estimates, not measured).
- **Memory risk (must re-measure in P1):** Full-stack memory with Qwen3.6 + Kokoro + Silero + Nemotron + Qwen3-ASR all loaded is **not measured**. The previous 44.96 GB machine peak (`bench/llm_common.py`) used the old Parakeet `transcribe_stream` 160 ms stack. Desktop baseline is already about 17 GB with 10-14 GB of swap file used, so keeping both STT models resident in MLX is a real risk. Re-measuring the full-stack peak is a P1 exit criterion (STT-3); if it misses budget, fall back to Parakeet offline for final decode.
- **Latency (must measure in P1):** Nemotron streaming takes 17-19 ms per 160 ms step and 12-17 ms to finalize. Per-utterance Qwen3-ASR latency on 5-15 s clips is **not measured** (estimate 300-500 ms for a 10 s utterance from measured 20-37x real-time offline speed) and sits between VAD end-of-speech and LLM start. Measuring 5-15 s latency is part of P1 exit criterion STT-3.
- **Normalizer and engine quirks:** Build a filled-pause normalizer in P1 (STT-2) mapping `ah`/`uh`/`er` variants to a canonical filled pause because Qwen3-ASR writes `"ah"` where other engines write `"uh"`. Qwen3-ASR also inserted an odd sentence break once (`"...read times of. Uh, the API."`). Nemotron mis-hears technical words (`"Redis"`, `"queries"`, `"cache"`), so its text must never feed the LLM or stored utterances.
- **Timing source:** Primary timing source is renamed from `parakeet_tdt` to `nemotron_stream` (`utterances.word_timings` and `session_metrics.timing_source`), with `vad_degraded` as the last resort. Because Qwen3-ASR produces no word timings, toastmasters filler counts come from normalized Qwen3-ASR text while timestamps come from Nemotron token timings.
- **Unverified gaps (tracked in P1 and P5):**
  - No scripted human filler recording; toastmasters filler accuracy is unverified against a human ground truth.
  - Per-utterance Qwen3-ASR latency (5-15 s) and full-stack 5-model memory peak are unmeasured.
  - Hard technical terms (`Kafka`, `Kubernetes`, `gRPC`, `CQRS`, `Cassandra`, and similar) are untested.
  - Singlish and accented speech are untested for all three engines (Parakeet, Nemotron, Qwen3-ASR).
  - The English-only Nemotron checkpoint (`nvidia/nemotron-speech-streaming-en-0.6b`, requires NeMo conversion) is untested.
  - Two-engine partial-vs-final disagreement behavior in live turns is untested.
  - Model licences are unverified (Qwen3-ASR is listed as Apache 2.0 by a third-party article; Nemotron licence is not verified; check both before shipping).

## Re-test trigger

First real toastmasters session filler review against a hand count; Singlish and accented speech tests on the user's voice; evaluation of the English-only Nemotron checkpoint (`nvidia/nemotron-speech-streaming-en-0.6b`, needs NeMo conversion); Qwen3-ASR or Nemotron model/version change (or `mlx-audio` / `parakeet-mlx` major version); full-stack memory peak or per-utterance latency miss in P1 (STT-3); a different microphone or recording setup used for toastmasters; real sessions showing missed or invented fillers or bad word timings.
