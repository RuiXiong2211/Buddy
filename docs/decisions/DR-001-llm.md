# DR-001: LLM, runtime, reasoning mapping, KV trim

Status: ACCEPTED (finalized 2026-12-09 on the user's instruction; measurements unchanged). Image review added the same day: post-session only, text answer, see "Image review".

## Question

Which local LLM, on which runtime, meets the three design section 2 GO criteria with the full voice stack resident, and how do we (a) map `reasoning=off|low|high` plus a thinking-token cap onto it, (b) reuse the prompt cache across turns, (c) trim the KV cache back to what the user heard after a barge-in, and (d) preempt prefill and decode when the user speaks?

All sizes below are decimal GB (10^9 bytes) unless marked GiB. The machine has 51.54 GB (48 GiB).

## Options

| Candidate | Result |
| :--- | :--- |
| Qwen4-35B-A3B-4bit-text (`mlx-community/Qwen4-35B-A3B-4bit-text`, 31.26 GB on disk) | **NOT RUN (unsupported by installed mlx-lm).** Stock `mlx-lm` 0.32.2 raises `ValueError: Model type qwen4_moe not supported`. Support needs an unmerged mlx-lm pull-request branch; installing it was denied by the permission classifier, and no workaround was attempted. The model card's own claim (unverified here) is a peak of about 32 GB in a short generation test on an M3 Ultra, against the 25.0 GB GO cap. Taken at face value that already misses the cap; it was not measured. |
| Qwen3.6-35B-A3B-4bit (`mlx-community/Qwen3.6-35B-A3B-4bit`, rev `38740b84`) | Measured. |
| gpt-oss-20b-MXFP4-Q4 (`mlx-community/gpt-oss-20b-MXFP4-Q4`, rev `f356f274`) | Measured. |

Runtime: `mlx-lm` 0.32.2 (`generate_step` with `prompt_cache`, own chunked prefill loop). `oMLX` was not evaluated.

## Environment

- macOS 27.0.1 (build 26A434), Apple M5 Pro, 48 GiB, AC power, power mode 2 in the AC profile (Low Power Mode off; `voice_agent.ops.power` passed before every run via `scripts/bench.sh`).
- `mlx` 0.32.5, `mlx-lm` 0.32.2, `mlx-audio` 0.6.10, `parakeet-mlx` 0.8.0, `onnxruntime` 1.32.0, `silero-vad` 5.1.2, Python 3.12.10.
- Offline (`HF_HUB_OFFLINE=1`). The only benchmark running; the user's desktop (Chrome, PyCharm, VS Code, a colima VM at about 1.6 to 1.9 GB, Claude sessions) stayed open. Idle desktop baseline: 17 to 20 GB "used" (psutil total minus available), `memory_pressure` free 82% before the first load.
- Resident stack for the go/no-go: Parakeet-TDT-0.6B-v2, Kokoro-82M (mlx-audio), Silero v5 loaded and warmed in the same process (1.61 GB MLX active), Postgres 17 running (13 MB RSS idle), plus the candidate LLM.
- Prefix: a 16,000-token system plus notes prompt (design text), prefilled in 512-token chunks into a fresh cache for every run. Turn: a 52 to 54-token user suffix asking for a long answer, 200 content tokens decoded. Sampler: temperature 0.7, top-p 0.95. `reasoning=high` runs decode up to 400 content tokens after a 2,048-token thinking cap.
- Pre-existing swap: 13 to 15 GB of the 14 GB swap file was already in use before any measurement (stale, from earlier pressure). Criterion "zero swapouts" is therefore the delta of the `vm_stat` Swapouts counter across each run window.

## Measurements

Raw JSON (all stamped):

- Go/no-go, first dataset (3 repeats x off/low/high, process warmed only at 2k depth): `bench/results/llm-gonogo-qwen36-20261209T003309+0800.json`, `bench/results/llm-gonogo-gpt-oss-20261209T003542+0800.json`
- Go/no-go, warm dataset (one discarded 16k-deep run first, then 5 repeats x off/low/high): `bench/results/llm-gonogo-qwen36-warm-20261209T004938+0800.json`, `bench/results/llm-gonogo-gpt-oss-warm-20261209T005249+0800.json`
- Spikes: `bench/results/spike-qwen36-20261209T003855+0800.json`, `bench/results/spike-gpt-oss-20261209T004244+0800.json`, TTFT vs suffix length `bench/results/spike-qwen36-20261209T010357+0800.json` and `bench/results/spike-gpt-oss-20261209T010411+0800.json`, gpt-oss reasoning-off quality `bench/results/spike-gptoss-off-20261209T004354+0800.json`
- Memory: `bench/results/llm-memory-qwen36-20261209T010934+0800.json`, `bench/results/llm-memory-gpt-oss-20261209T011000+0800.json`

### Model facts

| | Qwen3.6-35B-A3B-4bit | gpt-oss-20b-MXFP4-Q4 |
| :--- | :--- | :--- |
| On-disk safetensors | 20.40 GB (19.51 GB language model + 0.89 GB vision tower) | 11.18 GB |
| Loaded by mlx-lm (MLX active, LLM only) | 19.51 GB | 11.18 GB |
| Multimodal | Yes, the checkpoint is `Qwen3_5MoeForConditionalGeneration` with a 27-layer ViT (`vision_config`, `image_token_id`). mlx-lm drops all `vision_tower.*` weights in `sanitize()`, so it **loads text-only** (loaded size equals the language-model tensors). Images need `mlx-vlm` (0.8.4, tested, see "Image review"). | No. `GptOssForCausalLM`, text only. |
| Cache layout | 30 linear-attention layers (`ArraysCache`, constant recurrent state) + 10 full-attention `KVCache` | 12 sliding-window (128) `RotatingKVCache` + 12 full-attention `KVCache` |
| KV bytes after a 16k prefill | 0.395 GB (design assumed 1.5 to 2.5 GB) | 0.403 GB |
| Prefill, 16k tokens at step 512 | 7.4 to 8.0 s (2,000 to 2,160 tok/s) | 6.5 to 6.7 s (2,390 to 2,480 tok/s) |

The Qwen4 checkpoint declares `Qwen4MoeForConditionalGeneration` (in a `-text` repo); it was not loaded, so whether it carries a vision tower is unknown.

### Go/no-go (reasoning off, 200 decoded content tokens)

| Measure | Qwen3.6 | gpt-oss-20b |
| :--- | :--- | :--- |
| MLX peak, whole process (stack + LLM + 16k KV + scratch) | 22.18 GB | 13.69 GB |
| MLX peak attributable to the LLM (peak minus 1.61 GB stack), max over all 24 runs | 20.57 GB | 12.08 GB |
| Swapouts delta over each run window (24 runs each, all modes) | 0 in every run | 0 in every run |
| Decode mean tok/s, off (8 runs each) | 85.7, 87.5, 87.8, 86.3, 86.8, 86.4, 86.7, 87.2 | 80.6, 80.2, 80.2, 80.7, 80.5, 80.5, 80.5, 80.7 |
| tok/s at the P95 per-token latency (slow tail), off | 80.7 to 84.8 | 78.1 to 79.1 |
| Slowest single token, off (tok/s equivalent) | 65 to 68 | 60 to 62 |
| Cached-prefix TTFT, off, first run after warm-up at 2k depth only | 324 ms | 315 ms |
| Cached-prefix TTFT, off, warm (7 runs) | 162 to 172 ms | 138 to 168 ms |
| Decode mean tok/s, low (8 runs) | 86.2 to 87.9 | 80.3 to 80.7 |
| Decode mean tok/s, high (8 runs, context grows from 16k to about 18.5k) | 83.1 to 86.2 | 78.0 to 80.3 |

P95 is read as the slow tail: the 95th percentile of per-token latency converted to tok/s.

TTFT is measured from the call to the first decoded token with the 16k prefix already in the cache. The first measured turn in a fresh process cost 315 to 324 ms for both models (cold Metal shapes at depth); after one 16k-deep warm-up turn every run was at most 174 ms. A startup warm-up at 16k depth is therefore required.

TTFT depends on the turn length and the sampler. Natural-text suffixes, greedy, restored cache (`spike_llm ttft`):

| Suffix tokens | Qwen3.6 median TTFT | gpt-oss median TTFT |
| :--- | ---: | ---: |
| about 11 to 14 | 65 ms | 77 ms |
| about 26 to 29 | 78 ms | 130 ms |
| about 51 to 54 | 114 ms | 87 ms |
| about 101 to 104 | 180 ms | 110 ms |
| about 201 to 204 | 176 ms | 152 ms |
| about 401 to 404 | 267 ms | 226 ms |

The go/no-go harness (fresh prefill, temperature 0.7 and top-p 0.95 sampling) reads 163 to 174 ms for the same 52 to 54-token Qwen suffix that reads 114 ms greedy. Sampling or fresh-versus-restored cache state adds about 40 ms to the first token; the cause was not isolated. gpt-oss is non-monotonic in suffix length (26 tokens slower than 51), also unexplained. A 400-token user turn exceeds 200 ms on both.

### Reasoning mapping (tested; see section below for exact parameters)

| Mode | Qwen3.6 result | gpt-oss result |
| :--- | :--- | :--- |
| off | 0 thinking tokens in 8 of 8 runs; clean answers | native off does not exist; forced-final workaround, see below |
| low | cap 256 reached and forced closed in 8 of 8 runs; first content token at 3.1 s | native `low`: 14 to 45 analysis tokens, first content token 0.31 to 0.70 s in the 16k runs |
| high | cap 2,048 (9 runs): natural end at 1,583 and 1,842 tokens in 2 runs; forced close in the other 7; first content token 21 to 24 s | native `high`: 280 to 771 analysis tokens in 8 runs, natural end every time (cap 2,048 never reached in the 16k runs; reached in the 2k spike); first content token 3.6 to 9.8 s |

### KV trim and heard-prefix re-prefill (16k context, 60 tokens generated, then a barge-in)

| Measure | Qwen3.6 | gpt-oss-20b |
| :--- | :--- | :--- |
| Native `trim_prompt_cache` possible | No (`ArraysCache`) | No (`RotatingKVCache` once past its 128 window) |
| Checkpoint at the pre-assistant boundary | 0.25 ms | 0.09 ms |
| Restore (trim KV layers, restore the rest) | 2.0 ms | 3.0 ms |
| Re-prefill of the heard assistant turn | 50.7 ms (24 tokens) | 105.6 ms (25 tokens) |
| Barge-in to ready for the next user turn | 52.7 ms | 108.6 ms |
| Next-token logits vs a fresh full prefill of the same tokens | max abs diff 0.89 (bf16 noise), argmax equal, top-5 overlap 5 of 5 | max abs diff 0.375, argmax equal, top-5 overlap 5 of 5 |
| Cache offset vs fresh prefill | 16,059 = 16,059 | 16,056 = 16,056 |

### Prefix reuse, chunked prefill, cancel

| Measure | Qwen3.6 | gpt-oss-20b |
| :--- | :--- | :--- |
| Cached TTFT vs full re-prefill of the 16k prefix (25-token suffix, greedy) | 73 ms vs 7,608 ms (first call 184 ms) | 115 ms vs 6,340 ms (first call 160 ms) |
| Cached and uncached greedy tokens identical | yes | yes |
| 512-token chunk time at 8k to 16k depth (n=32) | p50 242, p95 267, max 270 ms | p50 200, p95 224, max 228 ms |
| Prefill-cancel latency, 12 random-time trials, 512 chunks | p50 145, p95 208, max 216 ms | p50 91, p95 169, max 172 ms |
| Preempted prefill resumes exactly (cancel after 3 chunks, 1,536 tokens, then finish) | logits diff 0.0 vs uninterrupted | logits diff 0.0 vs uninterrupted |
| Per-token cancel, loop exit after the event is set (40 trials) | p50 6.6, p95 9.5, max 9.7 ms | p50 6.5, p95 11.1, max 11.2 ms |
| Until the GPU is idle after `generator.close()` plus `mx.synchronize()` | p50 6.7, max 9.7 ms | p50 6.6, max 11.2 ms |

Worst-case prefill cancel latency is bounded by one chunk. Other chunk sizes were probed only on a growing 16k-plus cache, so those times are rough: Qwen3.6 256 / 512 / 1,024 / 2,048 tokens took 210 / 281 / 800 / 1,007 ms; gpt-oss 149 / 230 / 434 / 865 ms. Throughput on a 4k prefill rises with chunk size (Qwen3.6 1,892 / 2,425 / 2,789 / 2,910 tok/s at 256 / 512 / 1,024 / 2,048; gpt-oss 2,155 / 2,835 / 3,115 / 3,192).

### Memory with the full stack (Qwen3.6, the larger model)

| Measure | Value |
| :--- | :--- |
| `sysctl iogpu.wired_limit_mb` (read only, not changed) | 0 (system default) |
| Metal `max_recommended_working_set_size` | 40.20 GB |
| MLX peak, whole process | 22.18 GB (design GPU worst case 28.0 GB) |
| System wired peak during run | 26.5 GB |
| System used peak (psutil total minus available), desktop apps open | 44.96 GB, from a 17.12 GB baseline; minimum available 6.58 GB |
| Swapouts across stack load, LLM load and two 16k runs | 0 |

See DR-003 for the TTS and VAD figures and the interleaving test.

### Image review (post-session, text answer, Qwen3.6 alone via `mlx-vlm`)

Requirement: the user may submit an image after the live session ends and get a written review. Images never enter the live loop. The live voice stack (Parakeet, Kokoro, Silero) and the `mlx-lm` model are unloaded first, so this is a separate load with no live latency target. gpt-oss-20b is text-only and cannot do this.

Raw JSON: `bench/results/vlm-load-20261209T141052+0800.json`, `vlm-correctness-20261209T141103+0800.json`, `vlm-resolution-20261209T141157+0800.json`, `vlm-longcontext-20261209T141328+0800.json`, `vlm-review-20261209T141614+0800.json` (final; the `T141424` review file is truncated at 400 tokens and not valid for completion time). Two earlier runs aborted on a swapout while the swap file was about 95% full (`vlm-aborted-20261209T134614+0800.json`, `vlm-aborted-20261209T140930+0800.json`). The guard was then relaxed for this post-session job to: abort if available memory < 4 GB or swapouts exceed 1 GiB per task window. Swapouts are recorded in every result.

| Measure | Result |
| :--- | :--- |
| Load alone (`mlx-vlm`, offline) | 4.5 s, MLX active 20.40 GB (vision tower 0.893 GB included), 0 swapouts, available minimum 11.1 GB |
| Correctness, reasoning off, 4 fixtures x 2 questions (read text, count boxes, connection, tallest bar, handwritten-style note) | 8 of 8 |
| Image tokens by long side (16:9 diagram) | 512 px: 144; 1024: 576; 1568: 1,372; 2048: 2,304 (about pixels / 1024; the processor never downscales below 16.7 MP) |
| Empty-cache time to first token (p50 of 3), 512 / 1024 / 1568 / 2048 px | 199 / 557 / 1,186 / 2,480 ms; MLX peak 21.09 to 21.57 GB (nearly flat) |
| Image turn on a text prefix, 1024 px (576 tokens) | 8k prefix: 616 ms; 16k prefix: 1,429 ms |
| Image turn on a text prefix, 1568 px (1,372 tokens) | 8k prefix: 1,345 ms; 16k prefix: 2,238 ms; MLX peak 21.86 GB at most |
| Prefix prefill before the image turn | 8k: 3.7 s; 16k: 7.8 to 8.2 s |
| Written review of the diagram, to a complete answer (reasoning off / low with a 256-token thinking cap) | 6.7 to 8.7 s / 9.0 to 10.8 s (500 to 700 answer tokens); first answer word 0.6 to 1.3 s / 3.4 to 4.0 s |
| Swapouts in the long-context task | 23,532 pages (0.386 GB) over the task window, under the 1 GiB guard; none inside any single timed run |
| Available memory minimum | 4.58 GB in the long-context task (0.58 GB above the abort line); 8.6 to 11.1 GB in the others |

Not measured: dense or small-text documents (the fixtures use large text, so higher resolution may be needed for them), photos, more than one image per review, the cap or TTFT on a non-16:9 image, the memory effect of unloading the live stack first (the model ran alone). The live-turn variants (warm 16k turn, `mlx-vlm` text speed against `mlx-lm`, cache restore after an image turn) were deliberately not run. `mlx-vlm` uses its own `KVCache` and `ArraysCache` classes and keeps rope deltas on the model object, outside the cache, so the DR-001 checkpoint trick would need extra state if images were ever allowed in the live loop.

## Criteria vs measured

| Criterion (design section 2) | Threshold | Qwen3.6-35B-A3B | gpt-oss-20b | Qwen4-35B-A3B |
| :--- | :--- | :--- | :--- | :--- |
| 1. LLM weights + 16k KV + scratch, zero swapouts | <= 25.0 GB and 0 swapouts | 20.57 GB, 0 swapouts in 24 of 24 windows and in the memory run: **PASS** | 12.08 GB, 0 swapouts: **PASS** | NOT RUN (card claims about 32 GB, unverified) |
| 2. Sustained decode | >= 30 tok/s mean, P95 >= 25 tok/s | 85.7 to 87.8 mean, 80.7 to 84.8 at P95: **PASS** | 80.2 to 80.7 mean, 78.1 to 79.1 at P95: **PASS** | NOT RUN |
| 3. Cached-prefix TTFT at reasoning off | <= 200 ms | 162 to 172 ms warm, **324 ms on the first turn in a cold process**: **PASS after a 16k warm-up, FAIL without it** | 138 to 168 ms warm with a forced-final prefill that leaks reasoning text into speech in 1 of 6 samples; 315 ms cold. Native `low` is 276 to 459 ms to first content (n=6): **PASS only with a lossy workaround, FAIL natively** | NOT RUN |

Design assumptions that did not hold: KV at 16k is 0.40 GB, not 2.5 GB; Metal's recommended working set is 40.2 GB, not 32 to 36 GB; combined machine use with the desktop open peaked at 44.96 GB against the design's 41.1 GB worst case (the design table counts 11 GB for OS and browser; this desktop used 17 GB before loading anything, and the 27.8 GB increase exceeds the 22.2 GB MLX peak, which is inferred to be reclaimable file cache from the weight files).

## Decision

Use **Qwen3.6-35B-A3B-4bit on `mlx-lm`** as the live model, and the same weights through **`mlx-vlm`** for post-session image review (text answer only; load it after the live stack is unloaded, never alongside it). The live model needs a mandatory 16k-deep warm-up at startup. It is the only candidate with a true `off` mode, so criterion 3 is met without a quality-degrading workaround, and it has 4.4 GB of headroom under the 25.0 GB cap. gpt-oss-20b is the fallback for live voice when memory pressure appears (it saves 8.5 GB) at the price of a weaker off mode (use native `low`, accept 0.3 to 0.7 s to first content, or accept the leak risk). It cannot review images, so a session that needs image review must use Qwen3.6.

Image review: cap submitted images at 1,024 px on the long side (576 tokens) by default, with 1,568 px (1,372 tokens, `max_pixels` about 1,404,928) as the ceiling. 1,024 px was fast and correct in every test; 1,568 px was the largest size within a 2 s first-token assumption on an empty cache and 2.2 s on a 16k prefix. Re-encode larger uploads before submitting. The 2 s budget is an assumption, not a design figure.

Qwen4 stays unevaluated. Do not re-plan around it until a stock mlx-lm release supports `qwen4_moe` and it can be measured here.

Reasoning mapping (parameters verified by running them):

| Setting | Qwen3.6 | gpt-oss-20b |
| :--- | :--- | :--- |
| off | chat template `enable_thinking=False`; the generation prompt ends with `<think>\n\n</think>\n\n`. Built by hand as `<|im_start|>assistant\n<think>\n\n</think>\n\n`. | no native off. System message uses `Reasoning: low` (`reasoning_effort="low"`), and the generation prompt is `<|start|>assistant<|channel|>final<|message|>` (skips analysis). Leaked reasoning text in 1 of 6 samples; an empty analysis channel (`<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>`) leaked via a commentary channel in 1 of 6. Not recommended. |
| low | `enable_thinking=True` (generation prompt ends `<think>\n`) plus a thinking cap of 256 tokens, enforced by the caller | `reasoning_effort="low"` (native, 14 to 45 analysis tokens); cap 256 by the caller |
| high | `enable_thinking=True` plus a cap of 2,048 | `reasoning_effort="high"`; cap 2,048 by the caller |
| Cap enforcement (both) | Count tokens until `</think>` (token id 248069). At the cap, feed the ids of `\n</think>\n\n` and continue decoding. Tested with caps of 24 and 256 and a natural stop. No tag leaked into the content. | Count tokens until `<|channel|>final<|message|>` (ids 200005, final, 200008). At the cap, feed `<|end|><|start|>assistant<|channel|>final<|message|>` and continue. Tested with caps of 24 and 2,048. |
| Stop ids | 248046 (`<|im_end|>`) | 200002 (`<|return|>`), 200012 (`<|call|>`) |
| Prefix cache across modes | Identical prefix tokens for off, low and high, so the KV prefix is shared. | `off` and `low` share a prefix (both say `Reasoning: low`). `high` changes the system message, so it needs a full re-prefill. |

Prompt rendering rules found during the spikes:

- Build prompts incrementally from role constants (verified byte-identical to `apply_chat_template` for off, low and high on both models), not by re-rendering history.
- Qwen3.6's template drops the empty think block of completed turns when history is re-rendered, and gpt-oss's template writes `<|end|>` where the model emits `<|return|>`. A live cache that keeps the generated tokens therefore differs from section 7 rehydration. The fix is the same operation as the barge-in trim: after every assistant turn, restore the checkpoint taken before the assistant turn and prefill the canonical rendering of the heard (or full) text. Measured at 53 ms (Qwen3.6) and 109 ms (gpt-oss) for a 24 to 25-token turn.
- gpt-oss writes `Current date:` into the system message, which invalidates the prefix at midnight; pin the date string.

KV trim mechanism: neither model supports `trim_prompt_cache`. Take a checkpoint at the boundary after the user turn is prefilled: record `KVCache.offset` for the plain KV layers and deep-copy every other layer (recurrent state or rotating window; 0.1 to 0.3 ms). To trim, call `layer.trim(layer.offset - boundary)` on the KV layers and replace the others from the copy (2 to 3 ms), then prefill the canonical heard text. Verified against a fresh full prefill.

Preemption: own chunked prefill loop with `prefill_step_size = 512` and a cancel poll between chunks (worst case about 270 ms for Qwen3.6, 230 ms for gpt-oss, bounded by one chunk); per-token decode cancel by breaking out of `generate_step` (about 7 to 11 ms). `generate_step` keeps all yielded tokens in the cache, so no extra bookkeeping is needed.

## Consequences

- Single resident LLM of 19.5 GB; with Parakeet, Kokoro and Silero the process peaks at 22.2 GB of MLX memory. With the desktop open the machine peaked at 44.96 GB used with 6.6 GB available, so memory is tight but swap-free in every measured window. The Whisper fallback (+2 GB transient) was not measured; adding it to this peak would leave about 4.5 GB available (extrapolation, not measured).
- Startup must run a 16k-deep warm turn, or the first user turn costs about 320 ms to first token.
- A user turn above about 100 tokens (a long utterance) pushes TTFT toward 180 to 270 ms; the design's 120 ms median holds only for short turns.
- Qwen3.6 `low` costs 3.1 s before the first spoken word at 256 thinking tokens, outside the design's 1 to 3 s target for the toastmasters spoken evaluation. Use `off` for the spoken CRC, or cap `low` at about 128 tokens. `high` at a 2,048 cap costs 21 to 24 s, acceptable only for post-session work.
- The KV-trim and canonical re-prefill steps must be built as one controller operation that runs after every assistant turn, not only on barge-in.
- Image review is a post-session job: unload the `mlx-lm` model and the voice stack, load Qwen3.6 through `mlx-vlm` (about 4.5 s, 20.4 GB), answer in text, then unload. The live loop never carries images, which keeps the DR-001 checkpoint-and-restore and the live memory budget unchanged.
- `mlx-vlm` and `torchvision` are bench dependencies today. If image review ships, they move to the runtime dependencies, along with the image size cap.
- Memory margin during image review is thin on this desktop: the 16k-prefix cases dropped available memory to 4.6 GB with 0.39 GB of swapouts while the swap file was nearly full. Keep the guard (abort on under 4 GB available) and tell the user to close heavy apps before a review of a long session.
- Submitting an image in the middle of a live session is out of scope. It would need the `mlx-vlm` cache classes and rope deltas to work with checkpoint-and-restore, and the numbers above do not cover it.

## Re-test trigger

- Image review is wanted on dense or small-text documents, photos or several images at once: measure correctness and the size cap again.

- mlx-lm (or oMLX) ships `qwen4_moe`: measure Qwen4 against the three criteria.
- mlx-lm, mlx or macOS upgrade, or a different quantisation of Qwen3.6: repeat the go/no-go and the spikes.
- Real turns longer than 100 tokens are common, or measured end-to-end TTFT in P1 exceeds 200 ms.
- Memory pressure: any swapout during a session, or `available` under 4 GB at peak, triggers a move to gpt-oss-20b.
- The system `iogpu.wired_limit_mb` is changed from 0.
