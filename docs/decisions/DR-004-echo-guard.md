# DR-004: Echo guard

Status: ACCEPTED (2026-12-10). Measured once: 0 false barge-ins for every rule, including no guard, in a 10.9-minute open-speaker monologue with Chrome echo cancellation on. Ship rule C. One room, one volume, Chrome only.

## Question

With browser WebRTC echo cancellation on and the agent playing through the laptop speakers, how many false barge-ins does each candidate server-side echo-guard rule produce in a 10-minute agent monologue, and which rule do we ship?

The exit criterion from the design (section 14 and section 15, "unverified, benchmark first") is zero false barge-ins in a 10-minute open-speaker agent-monologue test at typical laptop speaker volume.

## Options

The recording is replayed offline with Silero VAD v5 (onnx, CPU, 32 ms windows, base threshold 0.5) against the known playback timeline. The user is silent, so every barge-in during playback is false.

| Rule | Behaviour while the agent is playing | Idle behaviour |
| :--- | :--- | :--- |
| none | reference: 100 ms confirmation, threshold 0.5 | same |
| **A** | raise the VAD threshold (swept at 0.6, 0.7, 0.8, 0.9), 100 ms confirmation | threshold 0.5, 100 ms |
| **B** | ignore user audio that overlaps the playback speech segments plus a 150 ms tail, 100 ms confirmation | threshold 0.5, 100 ms |
| **C** | require 200 ms of sustained voiced audio at threshold 0.5 | 100 ms barge-in |
| A+C | threshold 0.8 and 200 ms | 100 ms |

Notes:

- Playback speech segments for rule B are found by running the same Silero VAD on the monologue file and merging gaps shorter than 300 ms. "Playing" for rules A and C covers the whole monologue (the agent turn is in ACTIVE_SPEAKING throughout).
- The echo guard affects VAD and barge-in decisions only. Raw PCM, `client_seq` and the watermark are never altered (design C18). The harness replays decisions only.
- Headphones Mode (guard off, 100 ms) stays as the fallback and needs no measurement.

## Environment

Run on 2026-12-10, MacBook Pro (Apple M5 Pro, 48 GB), macOS 27.0.1 (build 26A434), AC power. Chrome 157.0.0.0 on the laptop's built-in speakers and microphone (headphones unplugged). Capture page: AudioContext 48 kHz, output latency 38 ms, base latency 5.3 ms, playback offset 521 ms. Track settings: `echoCancellation`, `noiseSuppression` and `autoGainControl` all true. Volume: the user's normal listening level; the user confirmed afterwards that the monologue was clearly audible (a numeric volume was not recorded). Room: quiet, user silent for the whole run. Monologue: Kokoro `af_heart`, 651.8 s of playback. Silero VAD v5 (onnx, CPU) from `silero-vad` 5.1.2.

## Measurements

Raw files:

- `bench/results/echo-recording-20261210T104904+0800.wav` (62.8 MB, git-ignored) and its `.json` sidecar.
- `bench/results/echo-20261210T105331+0800.json` (analysis).

The analysis reports, for the playback window and outside it: voiced runs >= 200 ms and >= 100 ms at threshold 0.5. It then gives false barge-ins per rule, the times of the first 20, the fraction of playback blocked by rule B, and a recommendation.

### Result (2026-12-10)

Recording: 654.25 s, covers the whole 651.8 s playback (`covers_playback` true, 20,370 playing frames). Voiced runs at threshold 0.5, during playback and outside it: 0 at 200 ms and 0 at 100 ms.

| Rule | False barge-ins | Fraction of playback blocked |
| :--- | :--- | :--- |
| none | 0 | 0% |
| A at 0.6, 0.7, 0.8, 0.9 | 0 each | 0% |
| B | 0 | 90.1% |
| C | 0 | 0% |
| A+C at 0.8 | 0 | 0% |

Extra checks, run after the analysis because zero for every rule, including none, looked too clean:

- Silero's highest speech probability in the whole recording was 0.095 (99.9th percentile 0.029), against a 0.5 threshold. The same VAD scores the monologue itself as speech in 84% of frames, so the VAD works.
- The recording is not silent: about -28 dBFS RMS overall, with peaks at full scale. About 90% of its energy is below 150 Hz (spectral centroid about 139 Hz against about 1,260 Hz for the monologue), and its loudness has no correlation with the playback (0.04). That is low-frequency thumps or rumble, not speech echo.
- Reading: Chrome's echo cancellation plus noise suppression removed the speech echo completely at this volume. The test therefore cannot rank the rules; the analyzer chose C only because it is first in preference order among ties.

Recommendation order, among rules with zero false barge-ins: C, A at 0.6 through 0.9, A+C, B. C comes first because it is the design baseline and ignores nothing. B comes last because it makes the agent deaf for the whole playback, so real barge-in is blocked.

## Criteria vs measured

| Criterion | Threshold | Measured | Verdict |
| :--- | :--- | :--- | :--- |
| False barge-ins, chosen rule, 10-minute monologue, laptop speakers | 0 (design, unverified) | 0 (rule C; also 0 with no guard) | PASS |
| Recording covers the full playback | `covers_playback` true | true (654.25 s recorded, 651.8 s playback) | PASS |
| Browser echo cancellation was on | track settings show it | `echoCancellation`, `noiseSuppression`, `autoGainControl` all true | PASS |
| Voiced runs outside playback (room noise sanity) | near zero | 0 at 100 ms and 200 ms; highest Silero probability 0.095 | PASS |
| Cost of chosen rule on real barge-in | not measurable here | not measured; rule C adds about 100 ms to a barge-in made during agent speech (200 ms vs 100 ms confirmation) | OPEN, check in P1 |

The harness cannot measure missed real barge-ins. Rule B's blocked fraction and rule A's raised threshold are proxies. A manual check in Phase 1 (interrupt the agent at normal speaking volume) must confirm the chosen rule still lets a real interruption through.

## Steps the user must follow

### 1. Generate the monologue (once)

Prerequisite: Kokoro (`mlx-community/Kokoro-82M-bf16`, voice `af_heart`) downloaded.

```bash
cd ~/Desktop/Projects/voice-agent
scripts/bench.sh echo_make_monologue
```

This writes `bench/fixtures/echo-monologue.wav` (24 kHz mono, about 10 to 11 minutes). It warns if the length is outside 9 to 11.5 minutes.

### 2. Run the echo session in Chrome

```bash
uv run python -m bench.echo_server
```

Open the URL it prints (`http://127.0.0.1:8790/bench/echo.html`) in Chrome only. The server binds to 127.0.0.1 and rejects any other Host or Origin. Then, as the page also says:

1. Use the laptop speakers. Unplug headphones and disconnect Bluetooth audio.
2. Set the volume to your normal listening level and leave it alone.
3. Use a quiet room. No other audio, no talking.
4. Allow microphone access when Chrome asks.
5. Press Start and leave the tab in front until it reports the upload is done (about 11 minutes). Do not speak.

The page records the mic with `echoCancellation`, `noiseSuppression` and `autoGainControl` all true, and refuses to continue if Chrome does not report echo cancellation on.

### 3. Analyze

Stop the server (Ctrl-C), then run the command the server printed:

```bash
scripts/bench.sh echo_analyze --recording bench/results/echo-recording-<timestamp>.wav
```

Repeat the session at a louder volume if the result is clean, to see the margin. (Not done on 2026-12-10; see the re-test trigger.)

## Decision

Ship **rule C**: while the agent is speaking, require 200 ms of sustained voiced audio at Silero threshold 0.5 before a barge-in fires; when idle, keep the 100 ms barge-in. Headphones Mode (guard off, 100 ms) stays as the fallback.

Why C: every rule scored zero, so the data does not separate them. C is the design baseline, makes the agent no less able to hear you (B blocks 90% of playback and is rejected), and gives margin against a louder volume or a worse room at a cost of about 100 ms on an interruption. Shipping no guard also passed on this run, but with one volume, one room and one browser as evidence, the extra 100 ms is cheap insurance. This is a judgment call, not something the measurement proves.

## Consequences

The chosen rule fixes the barge-in thresholds for `session/` (echo guard, hysteresis) and the Phase 1 exit test. Chrome echo cancellation must stay on in the client (`echoCancellation`, `noiseSuppression`, `autoGainControl` true); the result depends on it. Phase 1 must include a manual check that a real interruption at normal speaking volume still stops the agent with rule C, and a second echo run at a louder volume. Not verified: louder volume, other rooms, other browsers, external speakers, Bluetooth audio.

## Re-test trigger

A louder speaker volume or a different room than the one tested; a change in browser, laptop model or speaker volume habits; changes to Silero thresholds or the TTS voice; any false self-interruption seen in real use; the Phase 1 manual barge-in check failing to interrupt.
