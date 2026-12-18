from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from voice_agent.analysis.jobs import FIELD_BY_KIND, JobKey, JobKind
from voice_agent.config.analysis import (
    DIAGRAM_ANALYSIS_CONTEXT_TOKEN_BUDGET,
    DIAGRAM_ANALYSIS_MAX_TOKENS,
    DIAGRAM_ANALYSIS_MIN_AVAILABLE_GB,
    DIAGRAM_ANALYSIS_TIMEOUT_S,
    DIAGRAM_IMAGE_MAX_LONG_SIDE,
)


@dataclass(frozen=True, slots=True)
class AnalysisSettings:
    timeout_s: float = DIAGRAM_ANALYSIS_TIMEOUT_S
    min_available_gb: float = DIAGRAM_ANALYSIS_MIN_AVAILABLE_GB
    max_tokens: int = DIAGRAM_ANALYSIS_MAX_TOKENS
    max_long_side: int = DIAGRAM_IMAGE_MAX_LONG_SIDE
    token_budget: int = DIAGRAM_ANALYSIS_CONTEXT_TOKEN_BUDGET
    idle_poll_s: float = 0.05


def select_end_jobs(record: Mapping[str, Any], *, has_png: bool) -> list[tuple[JobKind, bool]]:
    jobs: list[tuple[JobKind, bool]] = []
    if has_png:
        status = _block_status(record, "diagram")
        if status != "done":
            jobs.append(("diagram", status != "pending"))
    mode = record.get("mode")
    if mode == "system_design":
        status = _block_status(record, "scorecard")
        if status not in ("done", "skipped"):
            jobs.append(("scorecard", status != "pending"))
    elif mode == "toastmasters":
        status = _block_status(record, "written_evaluation")
        if status not in ("done", "skipped"):
            jobs.append(("written_evaluation", status != "pending"))
    return jobs


def _block_status(record: Mapping[str, Any], kind: JobKind) -> str:
    field = FIELD_BY_KIND[kind]
    block = record.get(field)
    if isinstance(block, dict) and isinstance(block.get("status"), str):
        return str(block["status"])
    return "none"


class JobQueue:
    def __init__(self) -> None:
        self._queue: deque[JobKey] = deque()
        self._queued: set[JobKey] = set()
        self._deleted_sessions: set[str] = set()
        self._deleted_images: set[tuple[str, str]] = set()

    def __bool__(self) -> bool:
        return bool(self._queue)

    @property
    def pending_session_ids(self) -> tuple[str, ...]:
        return tuple(sid for sid, _, _ in self._queue)

    def has_session(self, session_id: str) -> bool:
        return any(sid == session_id for sid, _, _ in self._queued)

    def contains(self, job: JobKey) -> bool:
        return job in self._queued

    def is_deleted(self, session_id: str, image_id: str | None = None) -> bool:
        if session_id in self._deleted_sessions:
            return True
        return image_id is not None and (session_id, image_id) in self._deleted_images

    def enqueue(
        self,
        session_id: str,
        kind: JobKind,
        image_id: str | None,
        current: JobKey | None,
    ) -> bool:
        self._deleted_sessions.discard(session_id)
        if image_id is not None:
            self._deleted_images.discard((session_id, image_id))
        job: JobKey = (session_id, kind, image_id)
        if job in self._queued or current == job:
            return False
        self._queue.append(job)
        self._queued.add(job)
        return True

    def pop(self) -> JobKey | None:
        if not self._queue:
            return None
        job = self._queue.popleft()
        self._queued.discard(job)
        return job

    def mark_session_deleted(self, session_id: str) -> None:
        self._deleted_sessions.add(session_id)
        if self.has_session(session_id):
            self._queue = deque(job for job in self._queue if job[0] != session_id)
            self._queued = {job for job in self._queued if job[0] != session_id}

    def mark_image_deleted(self, session_id: str, image_id: str) -> None:
        self._deleted_images.add((session_id, image_id))
        target: JobKey = (session_id, "image_review", image_id)
        if target in self._queued:
            self._queue = deque(job for job in self._queue if job != target)
            self._queued.discard(target)

    def clear(self) -> None:
        self._queue.clear()
        self._queued.clear()
