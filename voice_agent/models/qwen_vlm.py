import contextlib
import gc
import io
from collections.abc import Callable
from typing import Any

from PIL import Image, UnidentifiedImageError

from voice_agent.analysis.prompt import ANALYSIS_SYSTEM_PROMPT
from voice_agent.config.analysis import (
    DEFAULT_VLM_MODEL_ID,
    DIAGRAM_ANALYSIS_MAX_TOKENS,
    DIAGRAM_IMAGE_HARD_CEILING,
    DIAGRAM_IMAGE_MAX_LONG_SIDE,
)
from voice_agent.gpu_worker import PRIORITY_NORMAL, GpuWorker
from voice_agent.models._hf import resolve_local_model_path
from voice_agent.models.qwen_cache import (
    QWEN_GENERATION_PROMPT_OFF,
    clear_mlx_cache,
    render_qwen_message,
    resolve_stop_ids,
    synchronize_gpu,
)

IMAGE_PAD = "<|vision_start|><|image_pad|><|vision_end|>"


def _fit_long_side(size: tuple[int, int], cap: int) -> tuple[int, int]:
    width, height = size
    long_side = max(width, height)
    if long_side <= cap:
        return width, height
    scale = cap / long_side
    return max(1, round(width * scale)), max(1, round(height * scale))


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def _open_image(image_png: bytes) -> Image.Image:
    if not image_png:
        raise ValueError("empty_image")
    try:
        img = Image.open(io.BytesIO(image_png))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("invalid_image") from exc
    width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError("empty_image")
    return img


def downscale_diagram_png(
    image_png: bytes,
    *,
    max_long_side: int = DIAGRAM_IMAGE_MAX_LONG_SIDE,
    hard_ceiling: int = DIAGRAM_IMAGE_HARD_CEILING,
) -> bytes:
    img = _open_image(image_png)
    cap = max(1, min(max_long_side, hard_ceiling))
    if max(img.size) <= cap:
        return image_png
    target = _fit_long_side(img.size, cap)
    rgb = _to_rgb(img).resize(target, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return buf.getvalue()


def decode_diagram_rgb(
    image_png: bytes,
    *,
    max_long_side: int = DIAGRAM_IMAGE_MAX_LONG_SIDE,
    hard_ceiling: int = DIAGRAM_IMAGE_HARD_CEILING,
) -> Image.Image:
    img = _open_image(image_png)
    cap = max(1, min(max_long_side, hard_ceiling))
    rgb = _to_rgb(img)
    if max(rgb.size) <= cap:
        return rgb
    return rgb.resize(_fit_long_side(rgb.size, cap), Image.Resampling.LANCZOS)


def build_vlm_prompt(context: str, *, system_prompt: str = ANALYSIS_SYSTEM_PROMPT) -> str:
    return (
        render_qwen_message("system", system_prompt)
        + render_qwen_message("user", IMAGE_PAD + context)
        + QWEN_GENERATION_PROMPT_OFF
    )


def _default_vlm_loader(model_id: str) -> tuple[Any, Any]:
    from mlx_vlm.utils import load

    path = resolve_local_model_path(model_id)
    loaded: Any = load(str(path))
    return loaded[0], loaded[1]


def _default_prepare_inputs(model: Any, processor: Any, image: Image.Image, prompt: str) -> Any:
    from mlx_vlm.utils import prepare_inputs

    return prepare_inputs(
        processor,
        images=[image],
        prompts=prompt,
        image_token_index=model.config.image_token_index,
    )


def _default_make_cache(model: Any) -> Any:
    from mlx_vlm.models.cache import make_prompt_cache

    lm = model.language_model
    lm._position_ids = None
    lm._rope_deltas = None
    return make_prompt_cache(lm)


def _default_generate_step(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.generate import generate_step

    return generate_step(*args, **kwargs)


def _default_greedy_sampler() -> Any:
    from mlx_lm.sample_utils import make_sampler

    return make_sampler(temp=0.0)


def _build_rope_kwargs(lm: Any, ids: Any, grid: Any, mask: Any) -> dict[str, Any]:
    import mlx.core as mx

    local, local_delta = lm.get_rope_index(ids, grid, None, mask)
    delta = int(local_delta.item()) if hasattr(local_delta, "item") else int(local_delta)
    return {
        "position_ids": local,
        "rope_deltas": mx.array([[delta]], dtype=mx.int32),
        "image_grid_thw": grid,
    }


def _close_generator(gen: Any) -> None:
    close = getattr(gen, "close", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()


def free_mlx_memory() -> None:
    gc.collect()
    synchronize_gpu()
    clear_mlx_cache()


class QwenVlmAnalyzer:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        model: Any,
        processor: Any,
        model_id: str = DEFAULT_VLM_MODEL_ID,
        system_prompt: str = ANALYSIS_SYSTEM_PROMPT,
        max_long_side: int = DIAGRAM_IMAGE_MAX_LONG_SIDE,
        prefill_step_size: int = 512,
        owns_worker: bool = True,
        prepare_inputs_fn: Callable[[Any, Any, Image.Image, str], Any] = _default_prepare_inputs,
        make_cache_fn: Callable[[Any], Any] = _default_make_cache,
        generate_step_fn: Callable[..., Any] = _default_generate_step,
        sampler_fn: Callable[[], Any] = _default_greedy_sampler,
        rope_kwargs_fn: Callable[[Any, Any, Any, Any], dict[str, Any]] = _build_rope_kwargs,
    ) -> None:
        self._worker = worker
        self._owns_worker = owns_worker
        self._model: Any = model
        self._processor: Any = processor
        self._model_id = model_id
        self._system_prompt = system_prompt
        self._max_long_side = max_long_side
        self._prefill_step_size = prefill_step_size
        self._prepare_inputs = prepare_inputs_fn
        self._make_cache = make_cache_fn
        self._generate_step = generate_step_fn
        self._sampler_fn = sampler_fn
        self._rope_kwargs = rope_kwargs_fn
        self._closed = False

    @property
    def model_name(self) -> str:
        return self._model_id

    @classmethod
    async def create(
        cls,
        *,
        model_id: str = DEFAULT_VLM_MODEL_ID,
        system_prompt: str = ANALYSIS_SYSTEM_PROMPT,
        max_long_side: int = DIAGRAM_IMAGE_MAX_LONG_SIDE,
        prefill_step_size: int = 512,
        worker: GpuWorker | None = None,
        loader: Callable[[str], tuple[Any, Any]] = _default_vlm_loader,
    ) -> "QwenVlmAnalyzer":
        owns_worker = worker is None
        gpu_worker = worker if worker is not None else GpuWorker(name="vlm-worker")
        try:
            model, processor = await gpu_worker.run_long(PRIORITY_NORMAL, loader, model_id)
        except BaseException:
            if owns_worker:
                gpu_worker.close()
            raise
        return cls(
            gpu_worker,
            model=model,
            processor=processor,
            model_id=model_id,
            system_prompt=system_prompt,
            max_long_side=max_long_side,
            prefill_step_size=prefill_step_size,
            owns_worker=owns_worker,
        )

    def _analyse_sync(self, image_png: bytes, context: str, max_tokens: int) -> str:
        if self._closed or self._model is None or self._processor is None:
            raise RuntimeError("diagram analyzer is closed")
        image = decode_diagram_rgb(image_png, max_long_side=self._max_long_side)
        prompt = build_vlm_prompt(context, system_prompt=self._system_prompt)
        out = self._prepare_inputs(self._model, self._processor, image, prompt)
        ids = out["input_ids"]
        pixel_values = out["pixel_values"]
        mask = out["attention_mask"]
        grid = out["image_grid_thw"]
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        stop_ids = resolve_stop_ids(tokenizer)
        cache = self._make_cache(self._model)
        extra = self._rope_kwargs(self._model.language_model, ids, grid, mask)
        gen: Any = None
        tokens: list[int] = []
        try:
            gen = self._generate_step(
                ids,
                self._model,
                pixel_values,
                mask,
                max_tokens=max_tokens,
                sampler=self._sampler_fn(),
                prompt_cache=cache,
                prefill_step_size=self._prefill_step_size,
                **extra,
            )
            for token, _ in gen:
                tok_id = int(token)
                if tok_id in stop_ids:
                    break
                tokens.append(tok_id)
                if len(tokens) >= max_tokens:
                    break
        finally:
            _close_generator(gen)
            del cache
            synchronize_gpu()
            clear_mlx_cache()
        text = str(tokenizer.decode(tokens))
        return text.strip()

    async def analyse(
        self,
        image_png: bytes,
        context: str,
        *,
        max_tokens: int = DIAGRAM_ANALYSIS_MAX_TOKENS,
    ) -> str:
        return await self._worker.run_long(
            PRIORITY_NORMAL, self._analyse_sync, image_png, context, max_tokens
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._model = None
        self._processor = None
        if self._owns_worker:
            self._worker.close()
        free_mlx_memory()
