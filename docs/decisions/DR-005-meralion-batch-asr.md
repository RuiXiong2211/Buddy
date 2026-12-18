# DR-005: MERaLiON-3-3B-ASR as a post-session batch transcriber (MER-0)

Status: ACCEPTED on 2026-12-09 on the user's instruction: **deferred, not in v1**. The measurements below stand; the build steps in the Decision are the path if it is revived.

## Question

Can this MacBook run MERaLiON-3-3B-ASR as a post-session batch transcriber (design section 8A), how fast and how large is it, and is its text different enough from Parakeet's to justify building MER-1?

## Options

1. **Official `MERaLiON/MERaLiON-3-3B-ASR` through `transformers` on MPS**, in an isolated virtual environment (measured).
2. The previous-generation official MLX build `MERaLiON/MERaLiON-2-3B-MLX` with the `mlx-meralion` package. Not run: needs an unvetted new package.
3. A third-party 8-bit MLX conversion of the 3-3B-ASR. Not run: unvetted weights.
4. Do not build the pass (Parakeet only).

## Environment

- macOS 27.0.1, Apple M5 Pro, 48 GiB, AC power, Low Power Mode off, offline after the download. The desktop apps were closed for these runs.
- Model revision `9f226d738dee62c60a2f43b0ab7b9a2585a132c3`, 3.31 B parameters, bf16, on MPS, eager attention (the model's own package says Gemma-2 soft-capping is wrong under sdpa).
- Isolated venv `bench/envs/meralion` (git-ignored, about 524 MB by `du`): `transformers` 4.50.1, `torch` 2.7.1, `numpy` 2.5.5, `tokenizers` 0.21.4, `huggingface-hub` 0.36.2, `safetensors` 0.8.0. The main project still runs `transformers` 5.27.0 and `torch` 2.15.0, untouched. The model's custom code imports `HybridCache`, which `transformers` 5.x removed, so the official model **does not load in the main environment**.
- Custom-code review: the three official files import only torch, numpy and transformers, with no network, subprocess, exec/eval or file writes. The tokenizer files were not reviewed beyond loading them.
- Prompt (from the `meralion-3-asr` package source, read only): `Instruction: Please transcribe this speech. \nFollow the text instruction based on the following audio: <SpeechHere>` through the model's chat template. Decoding: `max_new_tokens` 512, greedy, `no_repeat_ngram_size` 6, shipped `repetition_penalty` 1.05, leading `<SpeakerN>:` tag stripped.
- Input: one public Singapore podcast episode (36.03 min, MP3, 44.1 kHz stereo), converted to 16 kHz mono. There is **no reference transcript**. Silero chunks of at most 30 s, no overlap.

## Measurements

Raw JSON in `bench/results/`: `meralion-load-20261209T213656+0800.json`, `meralion-speed-{3min-20261209T213656,10min-20261209T214052,10min-opus-20261209T214510,full-20261209T220015}+0800.json`, `meralion-chunking-*`, `meralion-parakeet-{3min-20261209T220017,10min-20261209T220023}+0800.json`, `meralion-agreement-20261209T220358+0800.json`, `meralion-opus-vs-lossless-20261209T220403+0800.json`, `meralion-hallucination-20261209T220403+0800.json`, and the transcripts `meralion-transcript-{meralion,parakeet}-20261209T220350+0800.txt`. Earlier files with other timestamps are superseded (a cruder chunker, and a first analysis pass without the filler-free rows).

### Load and memory

| Measure | Value |
| :--- | :--- |
| Load time (weights in the page cache) | 2.2 s |
| MPS allocated after load | 6.61 to 6.66 GB |
| MPS driver peak, all runs | 7.90 GB |
| Process RSS after load / peak | 3.98 / 3.99 GB |
| Parakeet for comparison (MLX peak) | 3.1 to 3.2 GB |

### Speed (transcription wall time, excluding load and warm-up)

| Run | Audio | Chunks | Wall | x real time | Chunk p50 / p95 | Cold first chunk | Swapouts | Available minimum |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| 3 min | 180 s | 8 | 64.7 s | 2.78 | 7.9 / 10.8 s | 12.3 s | 0 | 17.1 GB |
| 10 min | 600 s | 26 | 219.3 s | 2.74 | 8.5 / 11.1 s | 12.1 s | 0 | 16.6 GB |
| 10 min from Opus | 600 s | 26 | 241.6 s | 2.48 | 9.3 / 13.6 s | 11.6 s | 0 | 16.6 GB |
| 36 min, full file | 2,162 s | 96 | 887.8 s | 2.44 | 9.2 / 13.8 s (max 23.2) | 9.7 s | 11,474 pages (0.188 GB) | 11.7 GB |
| Parakeet, 10 min | 600 s | n/a | 5.5 s | 109 | n/a | n/a | 0 | 21.0 GB |

Decoding runs at about 11 to 12 generated tokens per second throughout. MERaLiON is about 40 times slower than Parakeet here. One audio hour costs about 25 minutes. The design's planning guess (at least 10 times real time) was **not met**.

### Chunking (Silero, at most 30 s)

96 chunks for the full file: mean 22.5 s, p95 29.6 s, max 29.9 s. 5 of 96 are under 10 s because the cut takes a quality pause early. A tail under 10 s is merged into the previous chunk only when the result stays at or below 30 s, otherwise the combined span is re-split at the pause nearest its midpoint. This differs slightly from design section 8A.

### Agreement with Parakeet (10-minute excerpt; **not accuracy**, no reference exists)

| Direction | WER | Subs / dels / ins |
| :--- | ---: | :--- |
| Parakeet scored against MERaLiON | 17.2% | 93 / 247 / 5 |
| MERaLiON scored against Parakeet | 19.5% | 93 / 5 / 247 |
| Same, with uh/um/er/erm/hmm/mm removed | 15.4% / 17.1% | 93 / 204 / 5 |

Words: MERaLiON 1,768, Parakeet 2,010. The gap is mostly structure: Parakeet splits into sentence segments and keeps short interjections from the second speaker, while MERaLiON merges them into one text per chunk, writes disfluencies (`uh`, `um`, repeated words, `lah`) verbatim and expands numbers as words (0 digit tokens against Parakeet's 15). Singlish tokens in the 10 minutes: `lah` 4 against 0, `can` 6 against 6, no `lor`/`leh`/`sia`/`meh`/`hor`/`shiok`/`alamak`/`walao`/`wah` in either. This podcast has little Singlish, so it does not test the case that motivated the model.

Reading the first minute of both transcripts (text only, without listening): MERaLiON spells "Karl Trocki" correctly where Parakeet writes "Kao Troki", and keeps "lah" and "ya". Parakeet reads "they were unloading inventory" where MERaLiON writes "no futures loading inventory". Parakeet writes "My grandparents say tough" where MERaLiON writes "damn, our grandparents had it tough". Each wins on some words; no overall verdict is possible from this.

### Opus against lossless input (same chunk boundaries, 10-minute excerpt)

Disagreement between the two MERaLiON runs is 3.8% (40 subs / 25 dels / 12 ins); 8 of 26 chunks are identical after normalising. Differences are small (dropped `uh`, a few names, one garbled phrase). Opus input is about 10% slower, which was not investigated.

### Hallucination checks

No chunk was empty, none hit the 512-token cap, no long loop. Words per second: p50 3.3 to 3.4, max 5.1. Six short repeats ("no no no no", "ya ya ya ya", "okay" x6) were flagged on the full file; from the text they look like backchannel speech, unconfirmed by ear.

## Criteria vs measured

| Criterion | Threshold | Measured | Verdict |
| :--- | :--- | :--- | :--- |
| Fits in memory next to the desktop | peak well under the 25 GB LLM cap, zero swapouts in timed runs | 7.9 GB MPS, 4 GB RSS; one 0.19 GB swapout in the 36-minute window | PASS |
| Loads and runs offline on this machine | works | works, but only in an isolated `transformers` 4.50.1 environment | PASS with a constraint |
| Speed (design planning guess) | at least 10x real time | 2.44 to 2.78x | FAIL against the guess |
| Opus input costs little | small change | 3.8% disagreement, 10% slower | PASS |
| No empty or runaway chunks | none | none | PASS |
| More accurate than Parakeet | lower error against a reference | **unmeasured**; no reference transcript, one podcast, little Singlish | UNKNOWN |

## Decision

**Deferred out of v1 (user decision 2026-12-09).** v1 uses Parakeet for transcripts and the LLM for summaries and any cleanup. If the pass is revived, the following applies.

1. MERaLiON runs on this machine and fits easily, so MER-1 is feasible. Do not make it a default step.
2. Build MER-1 as an **optional, on-demand** post-session job: the user triggers it for a session or an uploaded file. It runs as a separate worker process in its own pinned environment (`transformers` 4.50.1, `torch` 2.7.1), one model resident at a time, after the live models are unloaded.
3. Keep Parakeet as the live engine and the only source of word timings. MERaLiON gives chunk-level timings only.
4. Before building MER-1, settle accuracy. Candidates, cheapest first:
   - hand-correct a 3 to 5 minute reference from this podcast (or from the user's own Singlish speech) and score both engines;
   - use the DR-002 filler-clip script as ground truth for read speech (a weak test: it is not Singlish);
   - ask whether the A10 benchmark repo's scrubbed-WER references can be reused.
5. Try to close the speed gap before judging cost (all unmeasured hypotheses): decode several chunks as a batch (decode is the bottleneck at 11 to 12 tokens per second per stream), fp16 instead of bf16, and an MLX build. Each needs its own measurement.

## Consequences

- The design needs a separate-process worker for MERaLiON with a pinned old `transformers`, because the model's custom code imports `HybridCache`. This is about 0.5 GB of disk for the venv plus 6.6 GB of weights.
- A one-hour session's user stream (not the whole hour, since only the user's speech is transcribed) takes up to about 25 minutes of GPU time at 2.4 times real time. That blocks the other post-session GPU jobs (final summary, image review) unless the queue is ordered. The pass cannot be the default step at session end.
- The plan's P4 estimate does not shrink; MER-1 stays conditional on step 4 above.

## Re-test trigger

- A reference transcript becomes available (re-score both engines).
- `transformers` supports the model's custom code (drop the isolated environment), or an official MLX build of the 3-3B-ASR appears (re-measure speed).
- Batch decoding, fp16 or a new runtime is tried.
- Real sessions show Parakeet missing Singlish words that matter.

## Not verified

True accuracy; anything beyond one podcast; whether the flagged repeats are real speech; why Opus input is slower; fp16 and CPU runs; chunk-boundary effects beyond a visual check; Parakeet on the full 36 minutes; the venv's physical disk use beyond `du`.
