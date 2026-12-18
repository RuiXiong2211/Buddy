import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

import psutil

from voice_agent.analysis.prompt import build_analysis_context, build_image_review_context
from voice_agent.config.analysis import DEFAULT_VLM_MODEL_ID
from voice_agent.models.protocols import LLM, DiagramAnalyzer
from voice_agent.models.qwen_vlm import downscale_diagram_png, free_mlx_memory
from voice_agent.scoring.parse import ScoreValidationError
from voice_agent.scoring.runner import run_scorecard_job, run_written_eval_job
from voice_agent.storage.images import get_image_review, get_image_review_bytes
from voice_agent.storage.sessions import SessionStore, utc_iso

logger = logging.getLogger(__name__)

_GB = float(1024**3)
JobKind = Literal["diagram", "scorecard", "written_evaluation", "image_review"]
JobKey = tuple[str, JobKind, str | None]
FIELD_BY_KIND: dict[str, str] = {
    "diagram": "diagram_analysis",
    "scorecard": "scorecard",
    "written_evaluation": "written_evaluation",
}


class CloseableBundle(Protocol):
    def close(self) -> None: ...


def get_available_memory_gb() -> float:
    return float(psutil.virtual_memory().available) / _GB


def close_analyzer(analyzer: Any) -> None:
    close_fn = getattr(analyzer, "close", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()
    free_mlx_memory()


def error_code_for_diagram(exc: BaseException, *, stage: str) -> str:
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ValueError):
        msg = str(exc).strip()
        if msg in ("empty_image", "invalid_image"):
            return msg
        return "invalid_image" if stage == "image" else "analysis_failed"
    if stage == "load":
        return "load_failed"
    return "analysis_failed"


def error_code_for_scoring(exc: BaseException) -> str:
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ScoreValidationError):
        return exc.code
    return "scoring_failed"


async def execute_diagram_job(
    *,
    session_id: str,
    store: SessionStore,
    analyzer_factory: Callable[[], Awaitable[DiagramAnalyzer]],
    analyzer_holder: list[DiagramAnalyzer | None],
    get_available_memory_gb: Callable[[], float],
    min_available_gb: float,
    max_long_side: int,
    max_tokens: int,
    token_budget: int,
    timeout_s: float,
    is_shutdown: Callable[[], bool],
    write_status: Callable[[str, str, dict[str, Any]], Awaitable[None]],
) -> None:
    record = await asyncio.to_thread(store.get_session, session_id)
    raw_png = await asyncio.to_thread(store.get_diagram_png, session_id)
    if record is None or raw_png is None:
        await write_status(
            session_id, "diagram_analysis", {"status": "failed", "error": "empty_image"}
        )
        return
    stage = "image"
    try:
        scaled_png = await asyncio.to_thread(
            downscale_diagram_png, raw_png, max_long_side=max_long_side
        )
        context = build_analysis_context(record, token_budget=token_budget)
        stage = "load"
        analyzer = await analyzer_factory()
        analyzer_holder[0] = analyzer
        avail_gb = await asyncio.to_thread(get_available_memory_gb)
        if avail_gb < min_available_gb:
            logger.warning(
                "diagram analysis aborted for %s: available memory %.2f GB < %.2f GB",
                session_id,
                avail_gb,
                min_available_gb,
            )
            await write_status(
                session_id, "diagram_analysis", {"status": "failed", "error": "not_enough_memory"}
            )
            return
        stage = "analyse"
        text = await asyncio.wait_for(
            analyzer.analyse(scaled_png, context, max_tokens=max_tokens),
            timeout=timeout_s,
        )
    except asyncio.CancelledError:
        if not is_shutdown():
            await write_status(
                session_id, "diagram_analysis", {"status": "failed", "error": "cancelled"}
            )
        raise
    except Exception as exc:
        code = error_code_for_diagram(exc, stage=stage)
        logger.exception("diagram analysis failed for %s (%s): %s", session_id, code, exc)
        await write_status(session_id, "diagram_analysis", {"status": "failed", "error": code})
        return
    cleaned = text.strip()
    if not cleaned:
        await write_status(
            session_id, "diagram_analysis", {"status": "failed", "error": "empty_response"}
        )
        return
    model_name = str(getattr(analyzer_holder[0], "model_name", DEFAULT_VLM_MODEL_ID))
    await write_status(
        session_id,
        "diagram_analysis",
        {"status": "done", "text": cleaned, "model": model_name, "finished_at": utc_iso()},
    )


async def execute_scoring_job(
    *,
    session_id: str,
    kind: str,
    store: SessionStore,
    llm: LLM | None,
    max_thinking_tokens: int,
    token_budget: int,
    timeout_s: float,
    cancel_event: asyncio.Event,
    is_shutdown: Callable[[], bool],
    write_status: Callable[[str, str, dict[str, Any]], Awaitable[None]],
) -> None:
    record = await asyncio.to_thread(store.get_session, session_id)
    if record is None:
        return
    if llm is None:
        await write_status(session_id, kind, {"status": "failed", "error": "model_unavailable"})
        return
    try:
        if kind == "scorecard":
            result = await run_scorecard_job(
                llm,
                record,
                max_thinking_tokens=max_thinking_tokens,
                timeout_s=timeout_s,
                token_budget=token_budget,
                cancel_event=cancel_event,
            )
        else:
            result = await run_written_eval_job(
                llm,
                record,
                max_thinking_tokens=max_thinking_tokens,
                timeout_s=timeout_s,
                token_budget=token_budget,
                cancel_event=cancel_event,
            )
    except asyncio.CancelledError:
        if not is_shutdown():
            await write_status(session_id, kind, {"status": "failed", "error": "cancelled"})
        raise
    except Exception as exc:
        code = error_code_for_scoring(exc)
        logger.exception("%s failed for %s (%s): %s", kind, session_id, code, exc)
        await write_status(session_id, kind, {"status": "failed", "error": code})
        return
    await write_status(session_id, kind, result)


async def execute_image_review_job(
    *,
    session_id: str,
    image_id: str,
    store: SessionStore,
    analyzer_factory: Callable[[], Awaitable[DiagramAnalyzer]],
    analyzer_holder: list[DiagramAnalyzer | None],
    get_available_memory_gb: Callable[[], float],
    min_available_gb: float,
    max_long_side: int,
    max_tokens: int,
    token_budget: int,
    timeout_s: float,
    is_shutdown: Callable[[], bool],
    write_image_status: Callable[[str, str, dict[str, Any]], Awaitable[None]],
) -> None:
    record = await asyncio.to_thread(store.get_session, session_id)
    review = await asyncio.to_thread(get_image_review, store, session_id, image_id)
    img_data = await asyncio.to_thread(get_image_review_bytes, store, session_id, image_id)
    if record is None or review is None or img_data is None:
        await write_image_status(
            session_id,
            image_id,
            {"status": "failed", "error": "empty_image", "finished_at": utc_iso()},
        )
        return
    raw_bytes, _ = img_data
    stage = "image"
    try:
        scaled_bytes = await asyncio.to_thread(
            downscale_diagram_png, raw_bytes, max_long_side=max_long_side
        )
        context = build_image_review_context(
            record, question=review.get("question", ""), token_budget=token_budget
        )
        stage = "load"
        analyzer = await analyzer_factory()
        analyzer_holder[0] = analyzer
        avail_gb = await asyncio.to_thread(get_available_memory_gb)
        if avail_gb < min_available_gb:
            logger.warning(
                "image review aborted for %s/%s: available memory %.2f GB < %.2f GB",
                session_id,
                image_id,
                avail_gb,
                min_available_gb,
            )
            await write_image_status(
                session_id,
                image_id,
                {"status": "failed", "error": "not_enough_memory", "finished_at": utc_iso()},
            )
            return
        stage = "analyse"
        text = await asyncio.wait_for(
            analyzer.analyse(scaled_bytes, context, max_tokens=max_tokens),
            timeout=timeout_s,
        )
    except asyncio.CancelledError:
        if not is_shutdown():
            await write_image_status(
                session_id,
                image_id,
                {"status": "failed", "error": "cancelled", "finished_at": utc_iso()},
            )
        raise
    except Exception as exc:
        code = error_code_for_diagram(exc, stage=stage)
        logger.exception("image review failed for %s/%s (%s): %s", session_id, image_id, code, exc)
        await write_image_status(
            session_id,
            image_id,
            {"status": "failed", "error": code, "finished_at": utc_iso()},
        )
        return
    cleaned = text.strip()
    if not cleaned:
        await write_image_status(
            session_id,
            image_id,
            {"status": "failed", "error": "empty_response", "finished_at": utc_iso()},
        )
        return
    model_name = str(getattr(analyzer_holder[0], "model_name", DEFAULT_VLM_MODEL_ID))
    await write_image_status(
        session_id,
        image_id,
        {
            "status": "done",
            "text": cleaned,
            "error": None,
            "model": model_name,
            "finished_at": utc_iso(),
        },
    )
