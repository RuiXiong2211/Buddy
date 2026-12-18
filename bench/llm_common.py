import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import gc
import re
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from voice_agent.ops.stamp import RESULTS_DIR

GB = 1e9
WORK_DIR = RESULTS_DIR.parent / "work"
NOTES_PATH = Path(
    os.environ.get(
        "VOICE_AGENT_NOTES_TEXT",
        "/Users/ruixionglim/Desktop/Projects/commons-vision/.scratch/voice-agent-final-design.md",
    )
)
MODELS = {
    "qwen36": "mlx-community/Qwen3.6-35B-A3B-4bit",
    "gpt-oss": "mlx-community/gpt-oss-20b-MXFP4-Q4",
}
PARAKEET_ID = "mlx-community/parakeet-tdt-0.6b-v2"
KOKORO_MLX_ID = "mlx-community/Kokoro-82M-bf16"
KOKORO_ONNX_ID = "fastrtc/kokoro-onnx"
VOICE = "af_heart"
LONG_ANSWER_PROMPT = (
    "Please write a detailed multi-paragraph answer of at least 500 words describing how you "
    "would design a URL shortening service: requirements, data model, id generation, caching, "
    "scaling and failure handling."
)
SYSTEM_PROMPT = "You are a helpful assistant."


def parse_vm_stat(text: str) -> dict[str, int]:
    values: dict[str, int] = {}
    size = re.search(r"page size of (\d+) bytes", text)
    if size:
        values["page_size"] = int(size.group(1))
    for line in text.splitlines():
        match = re.match(r'^"?([^":]+)"?:\s+(\d+)\.?\s*$', line)
        if match:
            values[match.group(1).strip().lower().replace(" ", "_")] = int(match.group(2))
    return values


def vm_counters() -> dict[str, int]:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    values = parse_vm_stat(out)
    keep = ("page_size", "pageouts", "pageins", "swapins", "swapouts", "pages_free")
    return {key: values.get(key, 0) for key in keep}


def swap_used_mb() -> float:
    out = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"used = ([\d.]+)M", out)
    return float(match.group(1)) if match else -1.0


def free_percentage() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True, check=True).stdout
    match = re.search(r"free percentage: (\d+)%", out)
    return int(match.group(1)) if match else -1


def postgres_rss_gb() -> float:
    total = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        if proc.info["name"] == "postgres" and proc.info["memory_info"]:
            total += proc.info["memory_info"].rss
    return total / GB


def mx_memory() -> dict[str, float]:
    import mlx.core as mx

    return {
        "mx_active_gb": mx.get_active_memory() / GB,
        "mx_peak_gb": mx.get_peak_memory() / GB,
        "mx_cache_gb": mx.get_cache_memory() / GB,
    }


def snapshot() -> dict[str, Any]:
    return {
        **mx_memory(),
        "rss_gb": psutil.Process().memory_info().rss / GB,
        "process_pageins": psutil.Process().memory_info().pageins,
        "postgres_rss_gb": postgres_rss_gb(),
        "vm": vm_counters(),
        "swap_used_mb": swap_used_mb(),
        "free_percentage": free_percentage(),
    }


def vm_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int]:
    keys = ("pageouts", "pageins", "swapins", "swapouts")
    return {key: after["vm"][key] - before["vm"][key] for key in keys}


class RssSampler:
    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self.peak = 0
        self.min_free_pages: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        proc = psutil.Process()
        while not self._stop.is_set():
            self.peak = max(self.peak, proc.memory_info().rss)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "RssSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def peak_gb(self) -> float:
        return self.peak / GB


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=float), pct))


def summarize(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": float(np.max(values)),
    }


def toks_per_s(latencies_ms: Sequence[float]) -> dict[str, float]:
    if not latencies_ms:
        return {}
    total_s = sum(latencies_ms) / 1000
    p95_ms = percentile(latencies_ms, 95)
    return {
        "mean_tok_s": len(latencies_ms) / total_s,
        "p95_latency_ms": p95_ms,
        "tok_s_at_p95_latency": 1000 / p95_ms if p95_ms > 0 else float("inf"),
        "min_tok_s": 1000 / max(latencies_ms),
    }


_CLAUSE_END = re.compile(r"[.!?;:]\s*$")


def clause_ready(text: str, min_comma_words: int = 8) -> bool:
    stripped = text.rstrip()
    if not stripped:
        return False
    if _CLAUSE_END.search(stripped) and not re.search(r"\d\.$", stripped):
        return True
    return stripped.endswith(",") and len(stripped.split()) >= min_comma_words


@dataclass(frozen=True)
class ChatFormat:
    key: str
    system: Callable[[str, str], str]
    user: Callable[[str], str]
    assistant: Callable[[str], str]
    generation_prompt: Callable[[str], str]
    stop_ids: frozenset[int]
    inject_close: str
    thinking_default: dict[str, bool] = field(default_factory=dict)


QWEN_THINK_OFF = "<think>\n\n</think>\n\n"


def qwen_system(text: str, mode: str) -> str:
    return f"<|im_start|>system\n{text}<|im_end|>\n"


def qwen_generation_prompt(mode: str) -> str:
    head = "<|im_start|>assistant\n"
    return head + (QWEN_THINK_OFF if mode == "off" else "<think>\n")


def gptoss_system(text: str, mode: str) -> str:
    effort = "low" if mode == "off" else mode
    return (
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
        f"Knowledge cutoff: 2024-06\nCurrent date: {time.strftime('%Y-%m-%d')}\n\n"
        f"Reasoning: {effort}\n\n# Valid channels: analysis, commentary, final. "
        "Channel must be included for every message.<|end|>"
        f"<|start|>developer<|message|># Instructions\n\n{text}\n\n<|end|>"
    )


def gptoss_generation_prompt(mode: str) -> str:
    return "<|start|>assistant" + ("<|channel|>final<|message|>" if mode == "off" else "")


QWEN = ChatFormat(
    key="qwen36",
    system=qwen_system,
    user=lambda text: f"<|im_start|>user\n{text}<|im_end|>\n",
    assistant=lambda text: f"<|im_start|>assistant\n{text}<|im_end|>\n",
    generation_prompt=qwen_generation_prompt,
    stop_ids=frozenset({248046}),
    inject_close="\n</think>\n\n",
)
GPT_OSS = ChatFormat(
    key="gpt-oss",
    system=gptoss_system,
    user=lambda text: f"<|start|>user<|message|>{text}<|end|>",
    assistant=lambda text: f"<|start|>assistant<|channel|>final<|message|>{text}<|end|>",
    generation_prompt=gptoss_generation_prompt,
    stop_ids=frozenset({200002, 200012}),
    inject_close="<|end|><|start|>assistant<|channel|>final<|message|>",
)
FORMATS = {"qwen36": QWEN, "gpt-oss": GPT_OSS}

REASONING_CAPS = {"off": 0, "low": 256, "high": 2048}


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


class ContentTracker:
    def __init__(self, key: str, tokenizer, mode: str):
        self.key = key
        self.in_content = mode == "off"
        self.recent: list[int] = []
        if key == "qwen36":
            self.think_end = encode(tokenizer, "</think>")[0]
        else:
            self.final_id = encode(tokenizer, "final")[0]

    def update(self, token: int) -> bool:
        if self.in_content:
            return True
        if self.key == "qwen36":
            self.in_content = token == self.think_end
            return False
        self.recent = (self.recent + [token])[-3:]
        if self.recent == [200005, self.final_id, 200008]:
            self.in_content = True
            return False
        return False


@dataclass
class TurnResult:
    tokens: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    is_content: list[bool] = field(default_factory=list)
    injected: bool = False
    stopped: bool = False
    cancelled: bool = False

    @property
    def think_tokens(self) -> int:
        return sum(1 for c in self.is_content if not c)

    @property
    def content_tokens(self) -> int:
        return sum(1 for c in self.is_content if c)

    def content_latencies_ms(self) -> list[float]:
        pairs = zip(self.times, self.times[1:], self.is_content[1:], self.is_content, strict=False)
        return [(b - a) * 1000 for a, b, now, prev in pairs if now and prev]

    def think_latencies_ms(self) -> list[float]:
        pairs = zip(self.times, self.times[1:], self.is_content[1:], self.is_content, strict=False)
        return [(b - a) * 1000 for a, b, now, prev in pairs if not now and not prev]

    def first_content_s(self) -> float | None:
        for t, c in zip(self.times, self.is_content, strict=True):
            if c:
                return t
        return None


def prefill(
    model, cache, ids: Sequence[int], step: int = 512, cancelled: Callable[[], bool] | None = None
) -> int:
    import mlx.core as mx

    done = 0
    while done < len(ids):
        if cancelled and cancelled():
            return done
        chunk = mx.array(list(ids[done : done + step]))[None]
        model(chunk, cache=cache)
        mx.eval([c.state for c in cache])
        done += chunk.shape[1]
    return done


def run_turn(
    model,
    tokenizer,
    fmt: ChatFormat,
    cache,
    suffix_ids: Sequence[int],
    mode: str,
    *,
    max_content: int,
    sampler,
    cap: int | None = None,
    cancelled: Callable[[], bool] | None = None,
    step: int = 512,
) -> TurnResult:
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    cap = REASONING_CAPS[mode] if cap is None else cap
    tracker = ContentTracker(fmt.key, tokenizer, mode)
    result = TurnResult()
    start = time.perf_counter()

    def consume(prompt_ids: Sequence[int], budget: int) -> str:
        for token, _ in generate_step(
            mx.array(list(prompt_ids)),
            model,
            max_tokens=budget,
            sampler=sampler,
            prompt_cache=cache,
            prefill_step_size=step,
        ):
            token = int(token)
            content = tracker.update(token)
            result.tokens.append(token)
            result.times.append(time.perf_counter() - start)
            result.is_content.append(content)
            if token in fmt.stop_ids:
                result.stopped = True
                return "stop"
            if cancelled and cancelled():
                result.cancelled = True
                return "cancel"
            if not tracker.in_content and result.think_tokens >= cap:
                return "cap"
            if result.content_tokens >= max_content:
                return "limit"
        return "limit"

    reason = consume(suffix_ids, max_content + cap + 16)
    if reason == "cap":
        result.injected = True
        tracker.in_content = True
        reason = consume(encode(tokenizer, fmt.inject_close), max_content + 16)
    return result


def make_sampler():
    from mlx_lm.sample_utils import make_sampler as _make

    return _make(temp=0.7, top_p=0.95)


def notes_token_ids(tokenizer, n_tokens: int) -> list[int]:
    ids = encode(tokenizer, NOTES_PATH.read_text())
    if len(ids) < n_tokens:
        ids = ids * (n_tokens // len(ids) + 1)
    return ids[:n_tokens]


def build_prefix(tokenizer, fmt: ChatFormat, mode: str, total_tokens: int = 16000) -> list[int]:
    before, after = fmt.user("\x00").split("\x00")
    head = encode(tokenizer, fmt.system(SYSTEM_PROMPT, mode) + before + "NOTES:\n")
    tail = encode(tokenizer, "\n" + after + fmt.assistant("Understood."))
    notes = notes_token_ids(tokenizer, total_tokens - len(head) - len(tail))
    return head + notes + tail


def user_suffix(tokenizer, fmt: ChatFormat, mode: str, text: str = LONG_ANSWER_PROMPT) -> list[int]:
    return encode(tokenizer, fmt.user(text) + fmt.generation_prompt(mode))


def cache_bytes(cache) -> int:
    return sum(c.nbytes for c in cache if not c.empty())


def cache_tokens(cache) -> int:
    return max((c.size() for c in cache), default=0)


def free_model_memory() -> None:
    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


@dataclass
class Stack:
    parakeet: Any
    kokoro: Any
    silero: "SileroVad"
    load_s: dict[str, float]


class SileroVad:
    def __init__(self):
        import onnxruntime as ort
        import silero_vad

        path = Path(silero_vad.__file__).parent / "data" / "silero_vad.onnx"
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)
        self.sr = np.array(16000, dtype=np.int64)

    def __call__(self, window: np.ndarray) -> float:
        x = np.concatenate([self.context, window.reshape(1, 512)], axis=1)
        outputs = self.session.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.state = np.asarray(outputs[1])
        self.context = x[:, -64:]
        return float(np.asarray(outputs[0])[0, 0])


def synth_mlx(kokoro, text: str) -> np.ndarray:
    parts = [
        np.array(r.audio, dtype=np.float32).reshape(-1)
        for r in kokoro.generate(text=text, voice=VOICE, speed=1.0, lang_code="a")
    ]
    return np.concatenate(parts)


def warm_stack(stack: Stack) -> None:
    import mlx.core as mx
    import soxr

    audio = synth_mlx(stack.kokoro, "Hello there, this is a short warm up sentence for the stack.")
    pcm16 = soxr.resample(audio, 24000, 16000).astype(np.float32)
    with stack.parakeet.transcribe_stream(context_size=(256, 16)) as stream:
        for start in range(0, len(pcm16), 2560):
            stream.add_audio(mx.array(pcm16[start : start + 2560]))
    stack.silero.reset()
    for start in range(0, len(pcm16) - 512, 512):
        stack.silero(pcm16[start : start + 512])


def load_stack() -> Stack:
    from huggingface_hub import snapshot_download
    from mlx_audio.tts.utils import load_model
    from parakeet_mlx import from_pretrained

    load_s: dict[str, float] = {}
    began = time.perf_counter()
    parakeet = from_pretrained(PARAKEET_ID)
    load_s["parakeet"] = time.perf_counter() - began
    began = time.perf_counter()
    kokoro = load_model(Path(snapshot_download(KOKORO_MLX_ID, local_files_only=True)))
    load_s["kokoro_mlx"] = time.perf_counter() - began
    began = time.perf_counter()
    silero = SileroVad()
    load_s["silero"] = time.perf_counter() - began
    stack = Stack(parakeet, kokoro, silero, load_s)
    warm_stack(stack)
    return stack


def load_llm(key: str):
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    path = snapshot_download(MODELS[key], local_files_only=True)
    began = time.perf_counter()
    loaded = load(path)
    return loaded[0], loaded[1], time.perf_counter() - began


def new_cache(model):
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(model)


def save_partial(name: str, payload: dict) -> Path:
    import json

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    path = WORK_DIR / f"{name}-partial.json"
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return path
