# DR-003: TTS runtime (and Silero VAD timing)

Status: ACCEPTED (finalized 2026-12-09 on the user's instruction; measurements unchanged)

## Question

Which Kokoro runtime gives the first audio chunk the design budgets (60 to 120 ms) at RTF < 0.1, and what does it cost the LLM when TTS synthesis shares the Metal GPU with decode (the design's section 2 "Metal contention" concern)? Does Silero VAD meet < 1 ms per 32 ms window?

## Options

1. `mlx-audio` 0.6.10, `mlx-community/Kokoro-82M-bf16`, on the single MLX worker thread (design default).
2. `kokoro-onnx` 0.6.1, `fastrtc/kokoro-onnx` (`kokoro-v1.0.onnx`), ONNX Runtime 1.32.0 on the CPU provider (the design fallback, frees about 1 GB of GPU memory).
3. The same ONNX model on the CoreML provider (tried because the design says "CPU/Core ML").

Piper (the design's last-resort fallback) was not evaluated.

## Environment

macOS 27.0.1 (26A434), Apple M5 Pro, 48 GiB, AC power, power mode 2 (Low Power Mode off), `mlx` 0.32.5, `mlx-audio` 0.6.10, `kokoro-onnx` 0.6.1, `onnxruntime` 1.32.0, `silero-vad` 5.1.2. Models: Kokoro mlx rev `a71e4d38`, kokoro-onnx rev `8d07950c`. Voice `af_heart`, speed 1.0, offline. The only benchmark running, user desktop open.

## Measurements

Raw JSON:

- TTS and Silero: `bench/results/tts-bench-20261209T005507+0800.json` (Silero re-run after a type-only code edit: `bench/results/tts-bench-20261209T010131+0800.json`)
- Interleave: `bench/results/tts-interleave-qwen36-20261209T005703+0800.json`, `bench/results/tts-interleave-gpt-oss-20261209T005855+0800.json`
- Combined stack memory: `bench/results/llm-memory-qwen36-20261209T010934+0800.json`

### First chunk and RTF (26 clauses of 5 to 12 words, 3 passes = 78 samples per engine, 3 warm-up calls first, no LLM loaded)

For a short clause the first chunk is the whole clause, so first-chunk time equals synthesis time. Time includes grapheme-to-phoneme conversion and voice loading. Mean audio per clause: 2.87 s (mlx-audio, untrimmed padding) and 2.28 s (kokoro-onnx, trimmed).

| Engine | First chunk p50 | p95 | p99 | max | RTF mean | RTF p95 | RTF max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mlx-audio (Metal) | 72.0 ms | 95.4 ms | 263.8 ms | 602.0 ms | 0.029 | 0.030 | 0.190 |
| kokoro-onnx, CPU, `create` | 313.6 ms | 389.0 ms | - | 427.1 ms | 0.136 | 0.147 | 0.155 |
| kokoro-onnx, CPU, `create_stream` | 320.6 ms | 403.1 ms | - | 439.5 ms | 0.139 | 0.150 | 0.155 |
| kokoro-onnx, CoreML provider, `create` | 379.2 ms | 465.9 ms | - | 509.1 ms | 0.163 | 0.181 | 0.187 |

mlx-audio peak MLX memory 1.68 GB for this phase. With the Qwen3.6 weights resident and the GPU idle, mlx-audio (20 clauses) measured p50 75.4 ms, p95 107.7 ms, max 267.0 ms, RTF p50 0.028. With gpt-oss resident: p50 75.6, p95 101.9, max 135.4 ms. The tail outliers (99th percentile 264 ms, maximum 602 ms) were not explained.

### LLM decode while TTS runs (Qwen3.6, 16,047-token context, 250 greedy decode tokens, 3 repeats; gpt-oss in brackets)

"Effective" tok/s counts wall time including time the decode loop is blocked by TTS. "Decode-only" excludes the blocked time.

| Scenario | LLM effective tok/s | Token gap p95 / max | TTS first chunk p50 (RTF p50) |
| :--- | :--- | :--- | :--- |
| A. LLM only | 88.9 to 90.0 [82.3 to 82.7] | 11.7 / 14.8 ms [12.4 / 16.0] | n/a |
| B. mlx-audio, serialized on the same thread, one call per clause (13 clauses) | 51.4 to 52.7 [53.2 to 53.4]; decode-only 87.9 to 88.5 [82.5 to 82.7] | 76 / 285 ms [40 / 249] | 127 to 130 ms [89 to 90] (clauses of about 19 tokens) |
| C. mlx-audio in a second thread, running back to back (100% duty) | 52.4 to 52.7 [59.9 to 60.4] | 33.7 / 43 ms [32 / 42] | 112 to 113 ms [150 to 157] (RTF 0.042) |
| D. kokoro-onnx CPU in a second thread, back to back | 78.0 to 78.5 [78.5 to 78.7] | 13.8 / 16.1 ms [13.4 / 13.9] | 306 to 321 ms [313 to 319] (RTF 0.15) |
| E. kokoro-onnx CPU serialized on the same thread | 21.4 to 21.5 [21.0 to 21.4] | 294 / 1,583 ms [127 / 1,268] | 615 to 626 ms |

No errors in any scenario, including concurrent MLX use from two threads.

### Silero VAD v5 (bundled ONNX, 10,240 windows of 512 samples = 327.7 s of Kokoro speech tiled, 71% of windows voiced)

| Path | p50 | p95 | p99 | max | Windows over 1 ms |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `onnxruntime`, CPU provider, 1 thread, numpy (what the server would use) | 0.064 ms | 0.069 ms | 0.090 ms | 0.263 ms (rerun; 0.300 ms first run) | 0 |
| pip package `OnnxWrapper` with torch tensors | 0.069 ms | 0.074 ms | 0.101 ms | 3.47 ms | 1 |

### Combined memory with the full stack

See DR-001: with Parakeet, Kokoro (mlx-audio) and Silero resident next to Qwen3.6, MLX peak 22.18 GB and zero swapouts. The three non-LLM models together held 1.61 GB of MLX memory after warm-up (design: about 3.1 GB for STT plus TTS plus VAD).

## Criteria vs measured

| Criterion | Threshold | Measured | Verdict |
| :--- | :--- | :--- | :--- |
| mlx-audio first chunk | 60 to 120 ms | p50 72.0, p95 95.4 ms; p99 264 ms, max 602 ms | PASS on median and p95; tail outliers unexplained |
| mlx-audio RTF | < 0.1 | mean 0.029, max 0.190 (one sample) | PASS |
| kokoro-onnx CPU first chunk | 60 to 120 ms | p50 314 ms, p95 389 ms | FAIL |
| kokoro-onnx CPU RTF | < 0.1 | mean 0.136 | FAIL |
| kokoro-onnx CoreML | same | p50 379 ms, RTF 0.163 | FAIL (worse than CPU) |
| LLM keeps >= 30 tok/s with TTS in the loop | >= 30 tok/s | worst effective 51.4 tok/s (serialized, Qwen3.6); 52.4 with 100% concurrent TTS | PASS |
| Silero per 32 ms window | < 1 ms | p50 0.064 ms, max 0.30 ms | PASS (15x margin on the median, 3x on the worst window) |

The design asked whether GPU interleaving stalls the LLM. Concurrent decode and synthesis on Metal are not free: with TTS running back to back, decode falls about 41% on Qwen3.6 (90 to 52 tok/s) and 27% on gpt-oss (82 to 60 tok/s), and TTS first-chunk latency rises from 72 to 113 ms (Qwen3.6) or 150 to 157 ms (gpt-oss). Serializing the two on the single worker thread (scenario B) leaves the decode rate untouched (decode-only 88 tok/s) and costs one blocked interval per clause: median 136 ms, worst 269 ms for clauses of about 19 tokens. CPU TTS is easier on decode (-12%) but cannot meet the first-chunk or RTF targets.

## Decision

Use **mlx-audio Kokoro-82M-bf16** on the single MLX worker, serialized with LLM decode (the design's original single-thread worker queue), not in a second thread. Keep `kokoro-onnx` on CPU only as a degraded fallback: it misses the first-chunk budget by about 3x. Silero VAD runs from `onnxruntime` directly (1 thread, CPU), not through the torch wrapper.

## Consequences

- Latency budget: TTS first chunk of about 72 ms median plus up to 95 ms at p95 fits the design's 90 ms stage-7 median. For clauses of about 19 tokens, synthesis takes 127 to 130 ms median on Qwen3.6 when serialized, so the opening clause should stay short (the design's 8-word opening clause rule) to hold the 60 to 120 ms budget.
- While a clause synthesizes, LLM tokens are delayed (median 136 ms, worst 269 ms). The audio produced per clause (about 3 s) is far longer than the stall, so playback does not starve in these runs, but the barge-in cancel poll must also run between synthesis calls (a whole-clause call is not interruptible; it is bounded by about 270 ms at this clause length).
- The first-chunk tail (99th percentile 264 ms, one 602 ms sample) is a latency risk for the P95 budget; the P1 per-stage log should record it.
- kokoro-onnx needs no GPU memory but would cost about 12% decode speed and 3x TTS latency; use only if GPU memory pressure forces it.
- Silero is not a bottleneck: 0.064 ms per window leaves the VAD thread idle 99.8% of the time.

## Re-test trigger

- mlx-audio or mlx upgrade, or macOS update.
- P1 end-to-end logs show the TTS stage above 140 ms median or p95 above 200 ms.
- A move to Piper, a different voice, or a different Kokoro quantisation.
- Any need to run TTS concurrently with decode (scenario C costs 41% of decode speed).
