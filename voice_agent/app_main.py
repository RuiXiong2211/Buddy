import argparse
import asyncio
import contextlib
import functools
import logging
import subprocess
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI

from voice_agent.analysis.coordinator import AnalysisCoordinator, get_available_memory_gb
from voice_agent.audio.compress import AudioCompressor
from voice_agent.config.analysis import DIAGRAM_ANALYSIS_TIMEOUT_S
from voice_agent.config.modes import DEFAULT_MODES_PATH, load_modes, load_personas
from voice_agent.http.app import DEFAULT_WEB_DIST, create_app
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.http.middleware import DEFAULT_PORT
from voice_agent.http.personas_api import DEFAULT_PREVIEW_DIR
from voice_agent.http.ws import LOW_POWER_WARNING, WebSocketSessionManager
from voice_agent.models.builders import (
    ALLOW_TEST_STALL_ENV,
    FAKE_MODELS_ENV,
    MODELS_ENV,
    STALL_LLM_ENV,
    ModelBundle,
    build_fake_diagram_analyzer,
    build_fake_models,
    build_real_diagram_analyzer,
    build_real_models,
    is_fake_models_env,
    make_live_gpu_worker,
    read_test_stall_s,
)
from voice_agent.models.protocols import DiagramAnalyzer
from voice_agent.models.residency import (
    DEFAULT_IDLE_CHECK_INTERVAL_S,
    MIN_LOAD_AVAILABLE_GB,
    ModelResidency,
)
from voice_agent.ops.power import low_power_mode_on, read_pmset
from voice_agent.ops.sampler import sampler_from_env
from voice_agent.ops.stamp import RESULTS_DIR
from voice_agent.search.index import SearchIndex
from voice_agent.session.playback import WatchdogConfig
from voice_agent.storage.sessions import SessionStore
from voice_agent.storage.settings import (
    is_start_unloaded_env,
    load_idle_unload_s,
    read_idle_unload_default_s,
)

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
WS_MAX_MESSAGE_BYTES = 1024 * 1024

__all__ = [
    "ALLOW_TEST_STALL_ENV",
    "FAKE_MODELS_ENV",
    "HOST",
    "MODELS_ENV",
    "STALL_LLM_ENV",
    "WS_MAX_MESSAGE_BYTES",
    "ModelBundle",
    "build_fake_diagram_analyzer",
    "build_fake_models",
    "build_real_diagram_analyzer",
    "build_real_models",
    "check_low_power_mode",
    "create_server_app",
    "default_latency_log_path",
    "is_fake_models_env",
    "main",
    "make_live_gpu_worker",
    "parse_args",
    "read_test_stall_s",
]


def check_low_power_mode() -> bool:
    try:
        return low_power_mode_on(read_pmset("-g"))
    except (OSError, subprocess.SubprocessError):
        return False


def default_latency_log_path() -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%S%z")
    return RESULTS_DIR / f"turns-{stamp}.jsonl"


def create_server_app(
    *,
    port: int = DEFAULT_PORT,
    modes_path: Path = DEFAULT_MODES_PATH,
    models_factory: Callable[[], Awaitable[ModelBundle]] | None = None,
    latency_log_path: Path | None = None,
    low_power_checker: Callable[[], bool] = check_low_power_mode,
    grace_timeout_s: float = 10.0,
    clock: Callable[[], float] = time.monotonic,
    watchdogs: WatchdogConfig | None = None,
    warm_up_tokens: int = 16000,
    session_token: str | None = None,
    web_dist_dir: Path | None = DEFAULT_WEB_DIST,
    data_dir: Path | None = None,
    analyzer_factory: Callable[[], Awaitable[DiagramAnalyzer]] | None = None,
    available_memory_gb_fn: Callable[[], float] = get_available_memory_gb,
    min_load_available_gb: float = MIN_LOAD_AVAILABLE_GB,
    analysis_timeout_s: float = DIAGRAM_ANALYSIS_TIMEOUT_S,
    audio_tools: Any | None = None,
    start_unloaded: bool | None = None,
    idle_unload_s: int | None = None,
    idle_check_interval_s: float = DEFAULT_IDLE_CHECK_INTERVAL_S,
    preview_dir: Path | None = DEFAULT_PREVIEW_DIR,
) -> FastAPI:
    modes = load_modes(modes_path)
    personas = load_personas(modes_path)
    store = SessionStore(data_dir)
    search_index = SearchIndex(store)
    store.set_change_hooks(
        on_changed=search_index.index_session, on_deleted=search_index.delete_session
    )
    chat_coord = ChatCoordinator()
    state: dict[str, Any] = {"models": None, "ready": False, "ready_reason": "warming_up"}
    app_ref: list[FastAPI] = []

    def factory() -> Awaitable[ModelBundle]:
        if models_factory is not None:
            return models_factory()
        if is_fake_models_env():
            return build_fake_models(warm_up_tokens=warm_up_tokens)
        return build_real_models(warm_up_tokens=warm_up_tokens)

    def vlm_factory() -> Awaitable[DiagramAnalyzer]:
        if analyzer_factory is not None:
            return analyzer_factory()
        if is_fake_models_env():
            return build_fake_diagram_analyzer()
        return build_real_diagram_analyzer()

    def set_models(bundle: ModelBundle | None) -> None:
        state["models"] = bundle
        if app_ref:
            app_ref[0].state.models = bundle

    def set_ready(is_ready: bool, reason: str = "ready") -> None:
        state["ready"] = is_ready
        state["ready_reason"] = reason
        if app_ref:
            app_ref[0].state.ready = is_ready
            app_ref[0].state.ready_reason = reason

    analysis_holder: list[AnalysisCoordinator] = []

    def has_live_session() -> bool:
        return ws_manager.active_session_id is not None or ws_manager.is_connecting

    audio_compressor = AudioCompressor(
        store=store, has_live_session=has_live_session, tools=audio_tools
    )

    def handle_session_ended(session_id: str) -> None:
        audio_compressor.schedule(session_id)
        if analysis_holder:
            analysis_holder[0].schedule_session_ended(session_id)

    resolved_start_unloaded = is_start_unloaded_env() if start_unloaded is None else start_unloaded
    idle_default_s = read_idle_unload_default_s()
    resolved_idle_s = (
        load_idle_unload_s(store.data_dir, idle_default_s)
        if idle_unload_s is None
        else max(0, int(idle_unload_s))
    )
    residency = ModelResidency(
        models_factory=factory,
        set_models=set_models,
        set_ready=set_ready,
        has_live_session=has_live_session,
        is_job_running=lambda: analysis_holder[0].is_busy() if analysis_holder else False,
        is_chat_busy=lambda: chat_coord.is_busy,
        on_loaded=lambda: analysis_holder[0].notify_idle() if analysis_holder else None,
        available_memory_gb_fn=available_memory_gb_fn,
        min_load_available_gb=min_load_available_gb,
        idle_unload_s=resolved_idle_s,
        idle_unload_default_s=idle_default_s,
        clock=clock,
        idle_check_interval_s=idle_check_interval_s,
        data_dir=store.data_dir,
    )

    ws_manager = WebSocketSessionManager(
        modes=modes,
        get_models=lambda: state["models"],
        is_ready=lambda: bool(state["ready"]),
        is_low_power_mode=low_power_checker,
        grace_timeout_s=grace_timeout_s,
        clock=clock,
        watchdogs=watchdogs,
        latency_log_path=default_latency_log_path()
        if latency_log_path is None
        else latency_log_path,
        session_store=store,
        on_session_ended=handle_session_ended,
        personas=personas,
        get_ready_reason=lambda: state["ready_reason"],
        on_activity=residency.record_activity,
    )

    analysis_coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=chat_coord,
        has_live_session=has_live_session,
        get_models=lambda: state["models"],
        set_models=set_models,
        set_ready=set_ready,
        rebuild_models=factory,
        analyzer_factory=vlm_factory,
        get_available_memory_gb_fn=available_memory_gb_fn,
        modes=modes,
        timeout_s=analysis_timeout_s,
        residency=residency,
    )
    analysis_holder.append(analysis_coord)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        if low_power_checker():
            logger.warning("%s", LOW_POWER_WARNING["message"])
        await asyncio.to_thread(store.secure_permissions)
        recovered = await asyncio.to_thread(store.recover_stale)
        if recovered:
            logger.info("recovered %d stale session(s) after an unclean shutdown", recovered)
        search_index.start_background_rebuild_if_needed()
        await audio_compressor.resume_pending()
        if resolved_start_unloaded:
            set_ready(False, "models_unloaded")
        else:
            loaded = await residency.load_now(force=True, check_memory=False)
            if not loaded:
                raise RuntimeError(residency.last_error or "failed to load live model bundle")
        residency.start_idle_monitor()
        sampler = sampler_from_env()
        if sampler is not None:
            sampler.start()
        try:
            yield
        finally:
            if sampler is not None:
                await sampler.stop()
            set_ready(False, "shutdown")
            chat_coord.cancel_active()
            await analysis_coord.shutdown()
            await ws_manager.shutdown()
            await audio_compressor.shutdown()
            await residency.shutdown()

    app = create_app(
        port=port,
        session_token=session_token,
        ws_manager=ws_manager,
        ready=False,
        lifespan=lifespan,
        web_dist_dir=web_dist_dir,
        session_store=store,
        modes=modes,
        personas=personas,
        chat_coordinator=chat_coord,
        analysis_coordinator=analysis_coord,
        audio_compressor=audio_compressor,
        search_index=search_index,
        model_residency=residency,
        preview_dir=preview_dir,
    )
    app_ref.append(app)
    return app


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Buddy local server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--modes", type=Path, default=DEFAULT_MODES_PATH)
    parser.add_argument("--latency-log", type=Path, default=None)
    parser.add_argument("--warm-up-tokens", type=int, default=16000)
    parser.add_argument("--fake-models", action="store_true")
    parser.add_argument("--start-unloaded", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
    factory: Callable[[], Awaitable[ModelBundle]] | None = None
    vlm_factory: Callable[[], Awaitable[DiagramAnalyzer]] | None = None
    use_fakes = args.fake_models or is_fake_models_env()
    if args.fake_models:
        factory = functools.partial(build_fake_models, warm_up_tokens=args.warm_up_tokens)
        vlm_factory = build_fake_diagram_analyzer
    mode_label = "fake-models" if use_fakes else "real-models"
    logger.info("starting Buddy (%s) on http://%s:%d/", mode_label, HOST, args.port)
    app = create_server_app(
        port=args.port,
        modes_path=args.modes,
        models_factory=factory,
        latency_log_path=args.latency_log,
        warm_up_tokens=args.warm_up_tokens,
        analyzer_factory=vlm_factory,
        start_unloaded=True if args.start_unloaded else None,
        min_load_available_gb=0.0 if use_fakes else MIN_LOAD_AVAILABLE_GB,
    )
    uvicorn.run(app, host=HOST, port=args.port, ws_max_size=WS_MAX_MESSAGE_BYTES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
