import argparse
import copy
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from bench.llm_common import (
    FORMATS,
    GB,
    MODELS,
    REASONING_CAPS,
    SYSTEM_PROMPT,
    TurnResult,
    build_prefix,
    encode,
    free_model_memory,
    make_sampler,
    notes_token_ids,
    prefill,
    run_turn,
    snapshot,
    summarize,
    toks_per_s,
    user_suffix,
    vm_counters,
    vm_delta,
)
from bench.llm_memory import SystemSampler
from bench.spike_llm import logits_gap, probe_logits
from voice_agent.ops.stamp import RESULTS_DIR, write_result

QWEN = FORMATS["qwen36"]
IMAGE_DIR = RESULTS_DIR.parent / "fixtures" / "images"
IMAGE_PAD = "<|vision_start|><|image_pad|><|vision_end|>"
BRIEF = " Answer in one short sentence."
MASTER_SIZE = (2048, 1152)
LONG_SIDES = (512, 1024, 1568, 2048)
CORRECTNESS_LONG_SIDE = 1024
MIN_AVAILABLE_GB = 4.0
MAX_SWAPOUT_BYTES = 2**30
TTFT_BUDGET_MS = 2000.0
FONT_DIRS = ("/System/Library/Fonts/", "/System/Library/Fonts/Supplemental/")
SANS = ("Helvetica.ttc", "Arial.ttf")
HAND = ("Bradley Hand Bold.ttf", "Noteworthy.ttc", "Chalkduster.ttf")
REVIEW_MAX_CONTENT = 1200
STATE: dict[str, Any] = {}


@dataclass(frozen=True)
class Question:
    text: str
    expected: tuple[tuple[str, ...], ...]


def normalize(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def answer_passes(answer: str, groups: Sequence[Sequence[str]]) -> bool:
    haystack = normalize(answer)
    return all(
        any(re.search(rf"(?<![\w.-]){re.escape(normalize(alt))}(?!\w)", haystack) for alt in group)
        for group in groups
    )


def fit_long_side(size: tuple[int, int], long_side: int) -> tuple[int, int]:
    scale = long_side / max(size)
    return max(1, round(size[0] * scale)), max(1, round(size[1] * scale))


def pick_cap(rows: Sequence[dict], ttft_budget_ms: float) -> dict | None:
    fits = [r for r in rows if r["passed"] and r["ttft_ms"] <= ttft_budget_ms]
    return max(fits, key=lambda r: r["image_tokens"], default=None)


def load_font(names: Sequence[str], size: int):
    from PIL import ImageFont

    for directory in FONT_DIRS:
        for name in names:
            if Path(directory, name).exists():
                return ImageFont.truetype(str(Path(directory, name)), size)
    return ImageFont.load_default(size)


def draw_text_screenshot():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1280, 800), "#f4f4f6")
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 1280, 56), fill="#d9d9de")
    for i, color in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        draw.ellipse((20 + i * 34, 18, 38 + i * 34, 36), fill=color)
    draw.text((560, 12), "notes.txt", font=load_font(SANS, 30), fill="#333333")
    lines = (
        "Invoice 48213 is due on 14 March 2027.",
        "The total amount payable is 3,275.60 SGD.",
        "Please remit payment to Kestrel Marine Logistics,",
        "account ending 7094, and quote reference ZK-5521.",
        "Late payments incur a two percent monthly fee.",
    )
    font = load_font(SANS, 40)
    for i, line in enumerate(lines):
        draw.text((60, 120 + i * 80), line, font=font, fill="#1b1b1f")
    return img


def draw_arrow(draw, start: tuple[int, int], end: tuple[int, int], width: int = 8) -> None:
    import math

    draw.line((start, end), fill="#222222", width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    tip = end
    left = (tip[0] - 40 * math.cos(angle - 0.4), tip[1] - 40 * math.sin(angle - 0.4))
    right = (tip[0] - 40 * math.cos(angle + 0.4), tip[1] - 40 * math.sin(angle + 0.4))
    draw.polygon([tip, left, right], fill="#222222")


def draw_diagram():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", MASTER_SIZE, "white")
    draw = ImageDraw.Draw(img)
    font = load_font(SANS, 52)
    boxes = {
        "Client": (60, 496),
        "Load Balancer": (520, 496),
        "API Server": (980, 496),
        "Cache": (1560, 180),
        "Database": (1560, 812),
    }
    width, height = 380, 160
    for label, (x, y) in boxes.items():
        draw.rectangle((x, y, x + width, y + height), fill="#dbe8ff", outline="#1d3b78", width=6)
        draw.text((x + width / 2, y + height / 2), label, font=font, fill="#111111", anchor="mm")
    mid = 496 + height // 2
    draw_arrow(draw, (60 + width, mid), (520, mid))
    draw_arrow(draw, (520 + width, mid), (980, mid))
    draw_arrow(draw, (980 + width, 540), (1560, 300))
    draw_arrow(draw, (980 + width, 612), (1560, 880))
    return img


def draw_bar_chart():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1200, 800), "white")
    draw = ImageDraw.Draw(img)
    draw.text((600, 50), "Monthly signups", font=load_font(SANS, 48), fill="#111111", anchor="mm")
    label_font = load_font(SANS, 40)
    values = {"Jan": 12, "Feb": 30, "Mar": 21, "Apr": 45, "May": 18}
    base_y = 700
    draw.line((100, base_y, 1100, base_y), fill="#222222", width=4)
    for i, (month, value) in enumerate(values.items()):
        x = 160 + i * 190
        top = base_y - value * 12
        draw.rectangle((x, top, x + 120, base_y), fill="#3b78c4")
        draw.text((x + 60, top - 30), str(value), font=label_font, fill="#111111", anchor="mm")
        draw.text((x + 60, base_y + 40), month, font=label_font, fill="#111111", anchor="mm")
    return img


def draw_handwritten_note():
    from PIL import Image, ImageDraw

    paper = Image.new("RGB", (1100, 700), (250, 244, 220))
    draw = ImageDraw.Draw(paper)
    for y in range(120, 700, 90):
        draw.line((0, y, 1100, y), fill=(214, 224, 238), width=2)
    layer = Image.new("RGBA", (1000, 500), (0, 0, 0, 0))
    font = load_font(HAND, 66)
    text = "Remember to call Dr. Tan\non Thursday at 3 pm about\nthe lab results."
    ImageDraw.Draw(layer).multiline_text(
        (10, 10), text, font=font, fill=(20, 30, 110, 255), spacing=24
    )
    layer = layer.rotate(3, expand=True, resample=Image.Resampling.BICUBIC)
    paper.paste(layer, (60, 80), layer)
    return paper


FIXTURES: dict[str, tuple[Callable[[], Any], tuple[Question, ...]]] = {
    "text": (
        draw_text_screenshot,
        (
            Question("What is the invoice number?", (("48213",),)),
            Question(
                "What are the last four digits of the account and what is the payment reference?",
                (("7094",), ("zk-5521",)),
            ),
        ),
    ),
    "diagram": (
        draw_diagram,
        (
            Question("How many boxes are in this diagram?", (("5", "five"),)),
            Question(
                "Which two boxes does the API Server send requests to?",
                (("cache",), ("database",)),
            ),
        ),
    ),
    "chart": (
        draw_bar_chart,
        (
            Question("Which month has the tallest bar?", (("apr", "april"),)),
            Question("What value is printed above the Mar bar?", (("21",),)),
        ),
    ),
    "handwritten": (
        draw_handwritten_note,
        (
            Question("Who should be called?", (("tan",),)),
            Question("On which day and at what time?", (("thursday",), ("3",))),
        ),
    ),
}


def write_fixtures() -> dict[str, Any]:
    from PIL import Image

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    images = {}
    for name, (draw, _) in FIXTURES.items():
        path = IMAGE_DIR / f"{name}.png"
        draw().save(path)
        images[name] = Image.open(path).convert("RGB")
    return images


def resized(image, long_side: int):
    from PIL import Image

    return image.resize(fit_long_side(image.size, long_side), Image.Resampling.LANCZOS)


class LmAdapter:
    def __init__(self, lm):
        self.lm = lm

    @property
    def layers(self):
        return self.lm.layers

    def __call__(self, inputs, cache=None, **_):
        return self.lm(inputs, cache=cache, logits_to_keep=1).logits


def reset_rope(lm) -> None:
    lm._position_ids = None
    lm._rope_deltas = None


def rope_delta(lm) -> int:
    return 0 if lm._rope_deltas is None else int(lm._rope_deltas.item())


def set_rope_delta(lm, delta: int) -> None:
    import mlx.core as mx

    lm._position_ids = None
    lm._rope_deltas = mx.array([[delta]], dtype=mx.int32)


def fresh_cache(model):
    from mlx_vlm.models.cache import make_prompt_cache

    reset_rope(model.language_model)
    return make_prompt_cache(model.language_model)


def is_kv(layer) -> bool:
    return type(layer).__name__ == "KVCache"


def cache_len(cache) -> int:
    return max((layer.offset for layer in cache if is_kv(layer)), default=0)


def cache_kinds(cache) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for layer in cache:
        kinds[type(layer).__name__] = kinds.get(type(layer).__name__, 0) + 1
    return kinds


def cache_gb(cache) -> float:
    return sum(layer.nbytes for layer in cache if not layer.empty()) / GB


@dataclass
class Checkpoint:
    offsets: list[int | None]
    saved: list[Any]
    delta: int


def take(cache, lm) -> Checkpoint:
    import mlx.core as mx

    offsets = [layer.offset if is_kv(layer) else None for layer in cache]
    saved = [None if is_kv(layer) else copy.deepcopy(layer) for layer in cache]
    mx.eval([layer.state for layer in saved if layer is not None])
    return Checkpoint(offsets, saved, rope_delta(lm))


def restore(cache, point: Checkpoint, lm, *, keep_rope: bool = False) -> None:
    import mlx.core as mx

    for i, layer in enumerate(cache):
        offset = point.offsets[i]
        if offset is not None:
            layer.trim(layer.offset - offset)
            continue
        cache[i] = copy.deepcopy(point.saved[i])
    mx.eval([layer.state for layer in cache])
    if not keep_rope:
        set_rope_delta(lm, point.delta)


@dataclass
class Rope:
    position_ids: Any
    delta: int


def text_rope(lm, offset: int, n: int) -> Rope:
    import mlx.core as mx

    delta = rope_delta(lm)
    positions = mx.arange(n, dtype=mx.int32) + (offset + delta)
    return Rope(mx.broadcast_to(positions[None, None, :], (3, 1, n)), delta)


@dataclass
class ImageTurn:
    ids: Any
    pixel_values: Any
    mask: Any
    grid: Any
    image_tokens: int
    preprocess_ms: float


def prepare_image_turn(model, processor, image, text: str) -> ImageTurn:
    from mlx_vlm.utils import prepare_inputs

    began = time.perf_counter()
    out = prepare_inputs(
        processor,
        images=[image],
        prompts=text,
        image_token_index=model.config.image_token_index,
    )
    ids = out["input_ids"]
    image_tokens = int((ids == model.config.image_token_index).sum().item())
    return ImageTurn(
        ids,
        out["pixel_values"],
        out["attention_mask"],
        out["image_grid_thw"],
        image_tokens,
        (time.perf_counter() - began) * 1000,
    )


def image_rope(lm, offset: int, turn: ImageTurn) -> Rope:
    local, local_delta = lm.get_rope_index(turn.ids, turn.grid, None, turn.mask)
    delta = rope_delta(lm)
    return Rope(local + (offset + delta), delta + int(local_delta.item()))


def generate_kwargs(rope: Rope, offset: int) -> dict[str, Any]:
    import mlx.core as mx

    positions = rope.position_ids
    if offset:
        positions = mx.concatenate([mx.zeros((3, 1, offset), dtype=positions.dtype), positions], -1)
    return {
        "position_ids": positions,
        "rope_deltas": mx.array([[rope.delta]], dtype=mx.int32),
    }


def decode_text(tok, tokens: Sequence[int]) -> str:
    return tok.decode([t for t in tokens if t not in QWEN.stop_ids])


def drive(
    model,
    cache,
    ids,
    *,
    max_tokens: int,
    sampler,
    turn: ImageTurn | None = None,
    step: int = 512,
    checkpoint_len: int | None = None,
    on_checkpoint: Callable[[int, Any], None] | None = None,
    think_cap: int | None = None,
    think_end: int | None = None,
) -> TurnResult:
    from mlx_vlm.generate import generate_step

    lm = model.language_model
    offset = cache_len(cache)
    n = ids.shape[1]
    extra: dict[str, Any] = {}
    if turn is None:
        extra.update(generate_kwargs(text_rope(lm, offset, n), offset))
    else:
        extra.update(generate_kwargs(image_rope(lm, offset, turn), offset))
        extra["image_grid_thw"] = turn.grid
    if checkpoint_len is not None:
        extra["prompt_cache_checkpoint"] = on_checkpoint
        extra["prompt_cache_checkpoint_len"] = checkpoint_len
    result = TurnResult()
    gen = generate_step(
        ids,
        model,
        None if turn is None else turn.pixel_values,
        None if turn is None else turn.mask,
        max_tokens=max_tokens,
        sampler=sampler,
        prompt_cache=cache,
        prefill_step_size=step,
        **extra,
    )
    closed = think_cap is None
    thinking = 0
    start = time.perf_counter()
    for token, _ in gen:
        result.tokens.append(int(token))
        result.times.append(time.perf_counter() - start)
        result.is_content.append(closed)
        if int(token) in QWEN.stop_ids:
            result.stopped = True
            break
        if int(token) == think_end:
            closed = True
        elif not closed and think_cap is not None:
            thinking += 1
            if thinking >= think_cap:
                result.injected = True
                break
    return result


def prefill_image_turn(model, cache, turn: ImageTurn, step: int = 512) -> None:
    import mlx.core as mx

    lm = model.language_model
    offset = cache_len(cache)
    feats = model.get_input_embeddings(
        turn.ids, turn.pixel_values, image_grid_thw=turn.grid, mask=turn.mask
    )
    rope = image_rope(lm, offset, turn)
    for start in range(0, turn.ids.shape[1], step):
        end = min(start + step, turn.ids.shape[1])
        lm(
            turn.ids[:, start:end],
            inputs_embeds=feats.inputs_embeds[:, start:end],
            cache=cache,
            position_ids=rope.position_ids[..., start:end],
            logits_to_keep=1,
        )
        mx.eval([layer.state for layer in cache])
    set_rope_delta(lm, rope.delta)


def vision_ms(model, turn: ImageTurn) -> float:
    import mlx.core as mx

    began = time.perf_counter()
    feats = model.get_input_embeddings(
        turn.ids, turn.pixel_values, image_grid_thw=turn.grid, mask=turn.mask
    )
    mx.eval(feats.inputs_embeds)
    return (time.perf_counter() - began) * 1000


def turn_summary(tok, turn: TurnResult) -> dict[str, Any]:
    return {
        "ttft_ms": turn.times[0] * 1000 if turn.times else None,
        "tokens": len(turn.tokens),
        "stopped_by_eos": turn.stopped,
        "decode": toks_per_s(turn.content_latencies_ms()),
        "text": decode_text(tok, turn.tokens),
    }


def window_stats(before: dict, after: dict, sampler: SystemSampler) -> dict[str, Any]:
    report = sampler.report()
    return {
        "mx_peak_gb": after["mx_peak_gb"],
        "mx_active_gb_end": after["mx_active_gb"],
        "system_available_min_gb": report["system_available_min_gb"],
        "system_used_peak_gb": report["system_used_peak_gb"],
        "swapouts_delta": vm_delta(before, after)["swapouts"],
        "vm_delta": vm_delta(before, after),
        "swap_used_mb_after": after["swap_used_mb"],
        "free_percentage_after": after["free_percentage"],
    }


def run_window(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    import mlx.core as mx

    free_model_memory()
    mx.reset_peak_memory()
    before = snapshot()
    with SystemSampler() as sampler:
        value = fn()
    after = snapshot()
    return {**value, **window_stats(before, after, sampler)}


class Watchdog:
    def __init__(self) -> None:
        self.page_size = int(
            subprocess.run(
                ["sysctl", "-n", "hw.pagesize"], capture_output=True, text=True, check=True
            ).stdout
        )
        self.max_swapout_pages = MAX_SWAPOUT_BYTES // self.page_size
        self.begin_window()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def begin_window(self) -> None:
        import mlx.core as mx

        self.base_swapouts = vm_counters()["swapouts"]
        self.swapouts_delta = 0
        self.available_min_gb = float("inf")
        mx.reset_peak_memory()

    def _run(self) -> None:
        import psutil

        ticks = 0
        while not self._stop.wait(0.25):
            ticks += 1
            available = psutil.virtual_memory().available / GB
            self.available_min_gb = min(self.available_min_gb, available)
            if available < MIN_AVAILABLE_GB:
                self.trip(f"available memory {available:.2f} GB under {MIN_AVAILABLE_GB} GB")
            if ticks % 4 == 0:
                self.swapouts_delta = vm_counters()["swapouts"] - self.base_swapouts
                if self.swapouts_delta > self.max_swapout_pages:
                    self.trip(f"swapouts {self.swapouts_delta} pages over {self.max_swapout_pages}")

    def stats(self) -> dict[str, Any]:
        import mlx.core as mx

        delta = vm_counters()["swapouts"] - self.base_swapouts
        return {
            "swapouts_delta_pages": delta,
            "swapouts_delta_gb": delta * self.page_size / GB,
            "swapout_abort_pages": self.max_swapout_pages,
            "page_size": self.page_size,
            "available_min_gb": self.available_min_gb,
            "mx_peak_gb": mx.get_peak_memory() / GB,
        }

    def trip(self, reason: str) -> None:
        import mlx.core as mx
        import psutil

        info = {
            "abort": reason,
            "stage": STATE.get("stage"),
            "swapouts_delta_pages_at_trip": vm_counters()["swapouts"] - self.base_swapouts,
            "page_size": self.page_size,
            "available_gb_at_trip": psutil.virtual_memory().available / GB,
            "available_min_gb": self.available_min_gb,
            "mx_active_gb_at_trip": mx.get_active_memory() / GB,
            "mx_peak_gb_at_trip": mx.get_peak_memory() / GB,
            "rss_gb_at_trip": psutil.Process().memory_info().rss / GB,
            "state": STATE,
        }
        path = write_result("vlm-aborted", info)
        print(f"ABORT: {reason}; {info}; wrote {path}", flush=True)
        os._exit(3)

    def __enter__(self) -> "Watchdog":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def load_vlm() -> tuple[Any, Any, dict[str, Any]]:
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import load

    path = snapshot_download(MODELS["qwen36"], local_files_only=True)
    mx.reset_peak_memory()
    before = snapshot()
    began = time.perf_counter()
    model: Any
    model, processor = load(path)
    load_s = time.perf_counter() - began
    free_model_memory()
    after = snapshot()
    vision_params: Any = tree_flatten(model.vision_tower.parameters())
    vision_gb = sum(v.nbytes for _, v in vision_params) / GB
    info = {
        "model": MODELS["qwen36"],
        "load_s": load_s,
        "mx_active_before_gb": before["mx_active_gb"],
        "mx_active_after_gb": after["mx_active_gb"],
        "mx_peak_during_load_gb": after["mx_peak_gb"],
        "vision_tower_gb": vision_gb,
        "rss_gb": after["rss_gb"],
        "vm_delta": vm_delta(before, after),
        "model_class": type(model).__name__,
        "language_model_class": type(model.language_model).__name__,
        "cache_kinds": cache_kinds(fresh_cache(model)),
        "image_token_index": model.config.image_token_index,
        "max_recommended_working_set_gb": int(mx.device_info()["max_recommended_working_set_size"])
        / GB,
    }
    return model, processor, info


def image_prompt(question: str) -> str:
    return (
        QWEN.system(SYSTEM_PROMPT, "off")
        + QWEN.user(IMAGE_PAD + question + BRIEF)
        + QWEN.generation_prompt("off")
    )


def greedy_sampler():
    from mlx_lm.sample_utils import make_sampler as make

    return make(temp=0.0)


def answer_image(model, processor, image, question: str, max_tokens: int = 80):
    turn = prepare_image_turn(model, processor, image, image_prompt(question))
    result = drive(
        model,
        fresh_cache(model),
        turn.ids,
        max_tokens=max_tokens,
        sampler=greedy_sampler(),
        turn=turn,
    )
    return turn, result


def task_correctness(model, processor, images) -> dict[str, Any]:
    tok = processor.tokenizer
    rows = []
    for name, (_, questions) in FIXTURES.items():
        image = resized(images[name], CORRECTNESS_LONG_SIDE) if name == "diagram" else images[name]
        for q in questions:
            turn, result = answer_image(model, processor, image, q.text)
            summary = turn_summary(tok, result)
            rows.append(
                {
                    "fixture": name,
                    "size": list(image.size),
                    "question": q.text,
                    "expected": [list(g) for g in q.expected],
                    "passed": answer_passes(summary["text"], q.expected),
                    "image_tokens": turn.image_tokens,
                    **summary,
                }
            )
            free_model_memory()
    return {"rows": rows, "passed": sum(r["passed"] for r in rows), "total": len(rows)}


def hold_answer(held: list, model, processor, image, question: str) -> dict[str, Any]:
    held.append(answer_image(model, processor, image, question, max_tokens=60))
    return {}


def resolution_case(model, processor, tok, image, long_side: int) -> dict[str, Any]:
    scaled = resized(image, long_side)
    row: dict[str, Any] = {"long_side": long_side, "size": list(scaled.size)}
    for key, q in zip(("count", "edges"), FIXTURES["diagram"][1], strict=True):
        answer_image(model, processor, scaled, q.text, max_tokens=4)
        ttfts: list[float] = []
        peaks: list[float] = []
        held: list[tuple[ImageTurn, TurnResult]] = []
        once = partial(hold_answer, held, model, processor, scaled, q.text)
        for _ in range(3):
            window = run_window(once)
            ttfts.append(held[-1][1].times[0] * 1000)
            peaks.append(window["mx_peak_gb"])
        turn, result = held[-1]
        text = decode_text(tok, result.tokens)
        row[key] = {
            "question": q.text,
            "text": text,
            "passed": answer_passes(text, q.expected),
            "ttft_ms": summarize(ttfts),
            "mx_peak_gb": max(peaks),
        }
        row["image_tokens"] = turn.image_tokens
        row["preprocess_ms"] = turn.preprocess_ms
        row["vision_ms"] = summarize([vision_ms(model, turn) for _ in range(3)])
    return row


def task_resolution(model, processor, images) -> dict[str, Any]:
    tok = processor.tokenizer
    rows = [resolution_case(model, processor, tok, images["diagram"], s) for s in LONG_SIDES]
    table = [
        {
            "long_side": r["long_side"],
            "image_tokens": r["image_tokens"],
            "ttft_ms": r["edges"]["ttft_ms"]["p50"],
            "passed": r["count"]["passed"] and r["edges"]["passed"],
        }
        for r in rows
    ]
    cap = pick_cap(table, TTFT_BUDGET_MS)
    return {
        "rows": rows,
        "ttft_budget_ms": TTFT_BUDGET_MS,
        "cap": cap,
        "cap_max_pixels": cap["image_tokens"] * 1024 if cap else None,
    }


def text_turn_ids(tok, total: int, question: str):
    import mlx.core as mx

    head = encode(tok, QWEN.user("\x00").split("\x00")[0])
    tail = encode(tok, question + "<|im_end|>\n" + QWEN.generation_prompt("off"))
    body = notes_token_ids(tok, total - len(head) - len(tail))
    return mx.array(head + body + tail)[None]


def warm16k_run(
    model,
    processor,
    tok,
    question: Question,
    *,
    image=None,
    text_tokens: int = 0,
    prefix_tokens: int = 16000,
) -> dict[str, Any]:
    import mlx.core as mx

    adapter = LmAdapter(model.language_model)
    prefix = build_prefix(tok, QWEN, "off", prefix_tokens)
    out: dict[str, Any] = {
        "kind": "image" if image is not None else "text",
        "prefix_tokens": len(prefix),
    }

    def run() -> dict[str, Any]:
        cache = fresh_cache(model)
        began = time.perf_counter()
        prefill(adapter, cache, prefix, step=512)
        out["prefill_s"] = time.perf_counter() - began
        out["prefill_peak_gb"] = mx.get_peak_memory() / GB
        mx.reset_peak_memory()
        out["cache_offset_before"] = cache_len(cache)
        turn = None
        if image is not None:
            text = QWEN.user(IMAGE_PAD + question.text + BRIEF) + QWEN.generation_prompt("off")
            turn = prepare_image_turn(model, processor, image, text)
            ids = turn.ids
            out["image_tokens"] = turn.image_tokens
            out["preprocess_ms"] = turn.preprocess_ms
        else:
            ids = text_turn_ids(tok, text_tokens, question.text + BRIEF)
        out["turn_tokens"] = ids.shape[1]
        result = drive(model, cache, ids, max_tokens=100, sampler=make_sampler(), turn=turn)
        out.update(turn_summary(tok, result))
        out["passed"] = answer_passes(out["text"], question.expected)
        out["cache_offset_after"] = cache_len(cache)
        out["rope_delta_after"] = rope_delta(model.language_model)
        return {}

    window = run_window(run)
    return out | window


def task_warm16k(model, processor, images) -> dict[str, Any]:
    tok = processor.tokenizer
    question = FIXTURES["diagram"][1][1]
    warm16k_run(model, processor, tok, question, text_tokens=600)
    cases = []
    for long_side in (1024, 1568):
        image = resized(images["diagram"], long_side)
        warm16k_run(model, processor, tok, question, image=image)
        image_runs = [warm16k_run(model, processor, tok, question, image=image) for _ in range(3)]
        tokens = image_runs[0]["turn_tokens"]
        warm16k_run(model, processor, tok, question, text_tokens=tokens)
        text_runs = [
            warm16k_run(model, processor, tok, question, text_tokens=tokens) for _ in range(3)
        ]
        cases.append(
            {
                "long_side": long_side,
                "turn_tokens": tokens,
                "image_ttft_ms": summarize([r["ttft_ms"] for r in image_runs]),
                "text_ttft_ms": summarize([r["ttft_ms"] for r in text_runs]),
                "image_peak_gb": max(r["mx_peak_gb"] for r in image_runs),
                "text_peak_gb": max(r["mx_peak_gb"] for r in text_runs),
                "image_runs": image_runs,
                "text_runs": text_runs,
            }
        )
    return {"cases": cases}


def textpath_run(model, tok, arm: str) -> dict[str, Any]:
    import mlx.core as mx

    adapter = LmAdapter(model.language_model)
    prefix = build_prefix(tok, QWEN, "off", 16000)
    suffix = user_suffix(tok, QWEN, "off")
    out: dict[str, Any] = {"arm": arm, "suffix_tokens": len(suffix)}

    def run() -> dict[str, Any]:
        cache = fresh_cache(model)
        began = time.perf_counter()
        prefill(adapter, cache, prefix, step=512)
        out["prefill_s"] = time.perf_counter() - began
        out["prefill_tok_s"] = len(prefix) / out["prefill_s"]
        if arm == "vlm":
            result = drive(
                model, cache, mx.array(suffix)[None], max_tokens=200, sampler=make_sampler()
            )
        else:
            result = run_turn(
                adapter, tok, QWEN, cache, suffix, "off", max_content=200, sampler=make_sampler()
            )
        out.update(turn_summary(tok, result))
        out["cache_gb"] = cache_gb(cache)
        out["cache_offset_after"] = cache_len(cache)
        return {}

    window = run_window(run)
    return out | window


def task_textpath(model, processor, images) -> dict[str, Any]:
    tok = processor.tokenizer
    arms = {}
    for arm in ("vlm", "mlx_lm_step"):
        textpath_run(model, tok, arm)
        runs = [textpath_run(model, tok, arm) for _ in range(3)]
        arms[arm] = {
            "runs": runs,
            "ttft_ms": summarize([r["ttft_ms"] for r in runs]),
            "decode_mean_tok_s": [r["decode"]["mean_tok_s"] for r in runs],
            "decode_tok_s_at_p95": [r["decode"]["tok_s_at_p95_latency"] for r in runs],
            "mx_peak_gb": max(r["mx_peak_gb"] for r in runs),
            "prefill_tok_s": [r["prefill_tok_s"] for r in runs],
        }
    return {
        "arms": arms,
        "dr001_mlx_lm": {"decode_tok_s": 86.7, "warm_ttft_ms": [162, 172], "mx_peak_gb": 20.57},
        "language_model_class": type(model.language_model).__name__,
        "cache_kinds": cache_kinds(fresh_cache(model)),
        "mlx_lm_generate_step_on_vlm_language_model": all(
            r["tokens"] > 0 for r in arms["mlx_lm_step"]["runs"]
        ),
    }


def task_cache(model, processor, images) -> dict[str, Any]:
    import mlx.core as mx

    tok = processor.tokenizer
    lm = model.language_model
    adapter = LmAdapter(lm)
    image = resized(images["diagram"], CORRECTNESS_LONG_SIDE)
    turn = prepare_image_turn(
        model, processor, image, QWEN.user(IMAGE_PAD + "Describe this diagram in two sentences.")
    )
    gen_ids = mx.array(encode(tok, QWEN.generation_prompt("off")))[None]
    prefix = build_prefix(tok, QWEN, "off", 16000)
    follow_up = QWEN.user("How many boxes did the diagram I showed you have?")
    probe = encode(tok, follow_up + QWEN.generation_prompt("off"))
    out: dict[str, Any] = {"prefix_tokens": len(prefix), "image_tokens": turn.image_tokens}

    def timed(fn) -> float:
        began = time.perf_counter()
        fn()
        return (time.perf_counter() - began) * 1000

    def build_reference(heard_turn: Sequence[int] | None):
        reference = fresh_cache(model)
        prefill(adapter, reference, prefix, 512)
        if heard_turn is not None:
            prefill_image_turn(model, reference, turn)
            prefill(adapter, reference, heard_turn, 512)
        return reference

    def run() -> dict[str, Any]:
        cache = fresh_cache(model)
        prefill(adapter, cache, prefix, 512)
        pre_image = take(cache, lm)
        out["image_prefill_ms"] = timed(lambda: prefill_image_turn(model, cache, turn))
        boundary = take(cache, lm)
        out["user_turn_tokens"] = turn.ids.shape[1]
        out["cache_offset_after_user_turn"] = cache_len(cache)
        out["rope_delta_after_image"] = rope_delta(lm)
        out["next_text_position"] = cache_len(cache) + rope_delta(lm)
        gen = drive(model, cache, gen_ids, max_tokens=60, sampler=greedy_sampler())
        out["assistant"] = turn_summary(tok, gen)
        heard_turn = encode(tok, QWEN.assistant(tok.decode(gen.tokens[:24])))
        out["heard_turn_tokens"] = len(heard_turn)

        out["restore_ms"] = timed(lambda: restore(cache, boundary, lm))
        out["reprefill_heard_ms"] = timed(lambda: prefill(adapter, cache, heard_turn, 512))
        after = probe_logits(adapter, cache, probe)
        reference = build_reference(heard_turn)
        ref_logits = probe_logits(adapter, reference, probe)
        out["logits_vs_fresh_prefill"] = logits_gap(after, ref_logits)
        out["cache_offset_restored"] = cache_len(cache)
        out["cache_offset_reference"] = cache_len(reference)
        del reference

        restore(cache, boundary, lm)
        set_rope_delta(lm, 0)
        prefill(adapter, cache, heard_turn, 512)
        control = probe_logits(adapter, cache, probe)
        out["control_rope_delta_lost_vs_fresh"] = logits_gap(control, ref_logits)

        restore(cache, boundary, lm)
        prefill(adapter, cache, heard_turn, 512)
        ids = mx.array(probe)[None]
        reply = drive(model, cache, ids, max_tokens=40, sampler=greedy_sampler())
        summary = turn_summary(tok, reply)
        out["follow_up_text_turn"] = summary | {
            "passed": answer_passes(summary["text"], (("5", "five"),))
        }

        restore(cache, pre_image, lm)
        evicted = probe_logits(adapter, cache, probe)
        text_only = build_reference(None)
        out["evict_image_logits_vs_fresh_text_only"] = logits_gap(
            evicted, probe_logits(adapter, text_only, probe)
        )
        out["cache_offset_evicted"] = cache_len(cache) - len(probe) + 1
        out["rope_delta_after_evict"] = rope_delta(lm)
        return {}

    return out | run_window(run)


def task_longcontext(model, processor, images) -> dict[str, Any]:
    tok = processor.tokenizer
    question = FIXTURES["diagram"][1][1]
    cases = []
    for prefix_tokens in (8000, 16000):
        for long_side in (1024, 1568):
            image = resized(images["diagram"], long_side)

            def run(image=image, prefix_tokens=prefix_tokens) -> dict[str, Any]:
                return warm16k_run(
                    model, processor, tok, question, image=image, prefix_tokens=prefix_tokens
                )

            run()
            runs = [run() for _ in range(2)]
            cases.append(
                {
                    "prefix_tokens": runs[0]["prefix_tokens"],
                    "long_side": long_side,
                    "image_tokens": runs[0]["image_tokens"],
                    "transcript_prefill_s": summarize([r["prefill_s"] for r in runs]),
                    "image_ttft_ms": summarize([r["ttft_ms"] for r in runs]),
                    "prefill_peak_gb": max(r["prefill_peak_gb"] for r in runs),
                    "image_turn_peak_gb": max(r["mx_peak_gb"] for r in runs),
                    "passed": [r["passed"] for r in runs],
                    "runs": runs,
                }
            )
    return {"cases": cases}


REVIEW_QUESTION = (
    "Review this system design diagram. Describe each component, how requests flow, "
    "and name one weakness."
)


def review_once(model, processor, tok, image, mode: str) -> dict[str, Any]:
    import mlx.core as mx

    cap = REASONING_CAPS[mode]
    text = (
        QWEN.system(SYSTEM_PROMPT, mode)
        + QWEN.user(IMAGE_PAD + REVIEW_QUESTION)
        + QWEN.generation_prompt(mode)
    )
    turn = prepare_image_turn(model, processor, image, text)
    cache = fresh_cache(model)
    think_end = encode(tok, "</think>")[0]
    began = time.perf_counter()
    first = drive(
        model,
        cache,
        turn.ids,
        max_tokens=cap + REVIEW_MAX_CONTENT,
        sampler=make_sampler(),
        turn=turn,
        think_cap=cap or None,
        think_end=think_end,
    )
    second = None
    first_content_s = first.first_content_s()
    if first.injected:
        inject = mx.array(encode(tok, QWEN.inject_close))[None]
        handoff_s = time.perf_counter() - began
        second = drive(model, cache, inject, max_tokens=REVIEW_MAX_CONTENT, sampler=make_sampler())
        first_content_s = handoff_s + second.times[0]
    total_s = time.perf_counter() - began
    final = second or first
    content = [t for t, c in zip(first.tokens, first.is_content, strict=True) if c]
    content += second.tokens if second else []
    thinking = [t for t, c in zip(first.tokens, first.is_content, strict=True) if not c]
    return {
        "mode": mode,
        "image_tokens": turn.image_tokens,
        "preprocess_ms": turn.preprocess_ms,
        "first_token_ms": first.times[0] * 1000,
        "thinking_tokens": len(thinking),
        "thinking_capped_and_closed": first.injected,
        "content_tokens": len(content),
        "first_content_s": first_content_s,
        "total_answer_s": total_s,
        "finished_by_eos": final.stopped,
        "answer": decode_text(tok, content),
    }


def task_review(model, processor, images) -> dict[str, Any]:
    tok = processor.tokenizer
    rows = []
    for long_side in (1024, 1568):
        image = resized(images["diagram"], long_side)
        answer_image(model, processor, image, REVIEW_QUESTION, max_tokens=4)
        for mode in ("off", "low"):
            for _ in range(2):
                row = run_window(partial(review_once, model, processor, tok, image, mode))
                rows.append({"long_side": long_side} | row)
    return {"rows": rows, "low_thinking_cap": REASONING_CAPS["low"]}


TASKS: dict[str, Callable[..., dict[str, Any]]] = {
    "correctness": task_correctness,
    "resolution": task_resolution,
    "longcontext": task_longcontext,
    "review": task_review,
    "warm16k": task_warm16k,
    "textpath": task_textpath,
    "cache": task_cache,
}
DEFAULT_TASKS = ("correctness", "resolution", "longcontext", "review")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*", choices=list(TASKS))
    args = parser.parse_args()
    images = write_fixtures()
    with Watchdog() as watchdog:
        STATE["stage"] = "loading"
        model, processor, info = load_vlm()
        info["watchdog"] = watchdog.stats()
        STATE["load"] = info
        print(f"wrote {write_result('vlm-load', info)}", flush=True)
        for name in args.tasks or DEFAULT_TASKS:
            STATE["stage"] = name
            watchdog.begin_window()
            began = time.perf_counter()
            result = TASKS[name](model, processor, images)
            result["task_s"] = time.perf_counter() - began
            result["watchdog"] = watchdog.stats()
            STATE[name] = "done"
            print(f"wrote {write_result(f'vlm-{name}', result)}", flush=True)
            free_model_memory()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
