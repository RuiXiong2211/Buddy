import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from voice_agent.storage.record import default_audio_block, has_content
from voice_agent.storage.sessions import (
    SCHEMA_VERSION,
    SessionStore,
    default_diagram_analysis,
    default_status_block,
    default_title_for,
    utc_iso,
)

logger = logging.getLogger(__name__)

SAVE_FAILED_WARNING: dict[str, Any] = {
    "type": "warning",
    "code": "save_failed",
    "message": "Could not save session to disk; continuing live session and retrying on next turn.",
    "recoverable": True,
}

_READ_ONLY_KEYS = frozenset(("notes", "diagram", "has_diagram_png", "resumable"))
_ACTIVE_STATES = frozenset(("active_listening", "active_thinking", "active_speaking"))


def _strict_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


class SessionRecorder:
    def __init__(
        self,
        *,
        store: SessionStore,
        session_id: str,
        mode: str,
        topic: str | None = None,
        persona: str | None = None,
        mode_config: Mapping[str, Any] | None = None,
        get_elapsed_ms: Callable[[], int] = lambda: 0,
        on_warning: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        audio_closer: Callable[[], Awaitable[Mapping[str, Any] | None]] | None = None,
        now_utc: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._session_id = session_id
        self._get_elapsed_ms = get_elapsed_ms
        self._on_warning = on_warning
        self._audio_closer = audio_closer
        self._now = now_utc or (lambda: datetime.now(UTC))
        self._lock = asyncio.Lock()
        self._warned = False
        self._pending_warning = False
        self._record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "id": session_id,
            "mode": mode,
            "title": default_title_for(mode, topic),
            "topic": (topic or "").strip(),
            "started_at": utc_iso(self._now()),
            "ended_at": None,
            "active_duration_ms": 0,
            "status": "in_progress",
            "turns": 0,
            "transcript": [],
            "diagram_analysis": default_diagram_analysis(),
            "scorecard": default_status_block(),
            "written_evaluation": default_status_block(),
            "audio": default_audio_block(),
        }
        if isinstance(persona, str) and persona.strip():
            self._record["persona"] = persona.strip()
        if isinstance(mode_config, Mapping) and mode_config:
            self._record["mode_config"] = dict(mode_config)

    def snapshot(self) -> dict[str, Any]:
        snap = {
            **self._record,
            "transcript": [dict(item) for item in self._record["transcript"]],
            "diagram_analysis": dict(self._record["diagram_analysis"]),
            "scorecard": dict(self._record["scorecard"]),
            "written_evaluation": dict(self._record["written_evaluation"]),
            "audio": {
                **self._record["audio"],
                "compression": dict(self._record["audio"]["compression"]),
            },
        }
        if isinstance(self._record.get("metrics"), dict):
            snap["metrics"] = dict(self._record["metrics"])
        if isinstance(self._record.get("mode_config"), dict):
            snap["mode_config"] = dict(self._record["mode_config"])
        if isinstance(self._record.get("context_summary"), dict):
            snap["context_summary"] = dict(self._record["context_summary"])
        return snap

    async def _emit_warning(self) -> None:
        if self._on_warning is None:
            return
        with contextlib.suppress(Exception):
            await self._on_warning(dict(SAVE_FAILED_WARNING))

    async def flush_pending_warning(self) -> None:
        if not self._pending_warning:
            return
        self._pending_warning = False
        await self._emit_warning()

    async def _persist(self, *, defer_warning: bool = False) -> None:
        async with self._lock:
            snap = self.snapshot()
            try:
                await asyncio.to_thread(self._store.save_session, snap)
            except Exception:
                logger.exception("failed to save session %s", self._session_id)
                if self._warned:
                    return
                self._warned = True
                if defer_warning:
                    self._pending_warning = True
                    return
                await self._emit_warning()

    async def start(self, *, defer_warning: bool = False) -> None:
        await self._persist(defer_warning=defer_warning)

    def set_audio_recording(self, enabled: bool) -> None:
        self._record["audio_recording"] = enabled
        self._record["audio"]["recorded"] = enabled

    def adopt(self, record: Mapping[str, Any]) -> None:
        stored = {k: v for k, v in record.items() if k not in _READ_ONLY_KEYS}
        audio = stored.get("audio")
        if isinstance(audio, Mapping):
            stored["audio"] = {k: v for k, v in audio.items() if k != "formats"}
        self._record.update(stored)

    async def _finalize_audio(self, *, compress: bool = True) -> None:
        closer, self._audio_closer = self._audio_closer, None
        if closer is None:
            return
        try:
            summary = await closer()
        except Exception:
            logger.exception("failed to close audio for session %s", self._session_id)
            return
        if summary is None:
            return
        recorded = summary.get("recorded") is True
        self._record["audio"] = {
            "recorded": recorded,
            "duration_ms": int(summary.get("duration_ms", 0)),
            "bytes": int(summary.get("bytes", 0)),
            "compression": {"status": "pending" if recorded and compress else "none"},
        }

    async def release(self) -> str:
        status = self._record["status"]
        if status in ("ended", "abandoned"):
            return status
        if not has_content(self._record):
            await self.mark_abandoned()
            return "abandoned"
        await self._finalize_audio(compress=False)
        self._record["status"] = "paused"
        elapsed = max(0, int(self._get_elapsed_ms()))
        self._record["active_duration_ms"] = max(int(self._record["active_duration_ms"]), elapsed)
        await self._persist(defer_warning=True)
        return "paused"

    async def mark_abandoned(self) -> None:
        if self._record["status"] in ("ended", "abandoned"):
            return
        await self._finalize_audio()
        self._record["status"] = "abandoned"
        elapsed = max(0, int(self._get_elapsed_ms()))
        self._record["active_duration_ms"] = max(int(self._record["active_duration_ms"]), elapsed)
        await self._persist(defer_warning=True)

    async def set_metrics(self, metrics: Mapping[str, Any]) -> None:
        self._record["metrics"] = dict(metrics)
        elapsed = max(0, int(self._get_elapsed_ms()))
        self._record["active_duration_ms"] = max(int(self._record["active_duration_ms"]), elapsed)
        await self._persist(defer_warning=True)

    async def mark_speech_eval_delivered(self) -> None:
        self._record["speech_eval_delivered"] = True
        await self._persist(defer_warning=True)

    async def set_context_summary(self, summary: Mapping[str, Any]) -> None:
        self._record["context_summary"] = dict(summary)
        await self._persist(defer_warning=True)

    async def handle_event(self, event: Mapping[str, Any], *, defer_warning: bool = False) -> None:
        ev_type = event.get("type")
        if ev_type == "transcript.final":
            await self._handle_transcript_final(event, defer_warning=defer_warning)
            return
        if ev_type == "session.state":
            await self._handle_state(event, defer_warning=defer_warning)

    async def _handle_transcript_final(
        self, event: Mapping[str, Any], *, defer_warning: bool
    ) -> None:
        speaker = event.get("speaker")
        if speaker not in ("user", "agent"):
            return
        raw_status = event.get("status", "final")
        status = raw_status if raw_status in ("final", "interrupted") else "final"
        turn_id = _strict_int(event.get("turn_id")) or 0
        played_ms = _strict_int(event.get("played_ms"))
        elapsed = max(0, int(self._get_elapsed_ms()))
        raw_at = _strict_int(event.get("session_start_ms"))
        at_ms = max(0, raw_at) if raw_at is not None else elapsed
        entry: dict[str, Any] = {
            "speaker": speaker,
            "text": str(event.get("text", "")),
            "status": status,
            "turn_id": turn_id,
            "played_ms": played_ms,
            "at_ms": at_ms,
        }
        for key in ("audio_start_ms", "audio_end_ms"):
            value = _strict_int(event.get(key))
            if value is not None:
                entry[key] = max(0, value)
        raw_end = _strict_int(event.get("session_end_ms"))
        if speaker == "user" and raw_end is not None:
            entry["end_ms"] = max(at_ms, raw_end)
        raw_wt = event.get("word_timings")
        if speaker == "user" and isinstance(raw_wt, list) and raw_wt:
            entry["word_timings"] = [dict(item) for item in raw_wt if isinstance(item, Mapping)]
        transcript: list[dict[str, Any]] = self._record["transcript"]
        transcript.append(entry)
        self._record["turns"] = len(transcript)
        self._record["active_duration_ms"] = max(
            int(self._record["active_duration_ms"]), elapsed, at_ms
        )
        await self._persist(defer_warning=defer_warning)

    async def _handle_state(self, event: Mapping[str, Any], *, defer_warning: bool) -> None:
        state = event.get("state")
        if not isinstance(state, str):
            return
        raw_ms = _strict_int(event.get("session_ms"))
        elapsed = max(0, raw_ms if raw_ms is not None else int(self._get_elapsed_ms()))
        cur = self._record["status"]
        if state == "paused":
            if cur in ("paused", "ended"):
                return
            self._record["status"] = "paused"
            self._record["active_duration_ms"] = max(
                int(self._record["active_duration_ms"]), elapsed
            )
            await self._persist(defer_warning=defer_warning)
            return
        if state in _ACTIVE_STATES:
            if cur != "paused":
                return
            self._record["status"] = "in_progress"
            self._record["active_duration_ms"] = max(
                int(self._record["active_duration_ms"]), elapsed
            )
            await self._persist(defer_warning=defer_warning)
            return
        if state == "ended":
            if cur == "ended":
                return
            await self._finalize_audio()
            self._record["status"] = "ended"
            self._record["ended_at"] = utc_iso(self._now())
            self._record["active_duration_ms"] = max(
                int(self._record["active_duration_ms"]), elapsed
            )
            has_png = False
            with contextlib.suppress(Exception):
                has_png = await asyncio.to_thread(self._store.has_diagram_png, self._session_id)
            if has_png and self._record["diagram_analysis"].get("status") not in (
                "done",
                "pending",
                "running",
            ):
                self._record["diagram_analysis"] = {"status": "pending"}
            if self._record["mode"] == "system_design" and self._record["scorecard"].get(
                "status"
            ) not in ("done", "pending", "running", "skipped"):
                self._record["scorecard"] = {"status": "pending"}
            if self._record["mode"] == "toastmasters" and self._record["written_evaluation"].get(
                "status"
            ) not in ("done", "pending", "running", "skipped"):
                self._record["written_evaluation"] = {"status": "pending"}
            await self._persist(defer_warning=defer_warning)
