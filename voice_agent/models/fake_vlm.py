import asyncio
from typing import Any

from voice_agent.config.analysis import DIAGRAM_ANALYSIS_MAX_TOKENS
from voice_agent.gpu_worker import GpuWorker


def _extract_section_line(context: str, heading: str) -> str:
    idx = context.find(heading)
    if idx < 0:
        return ""
    line_end = context.find("\n", idx)
    if line_end < 0:
        return ""
    body = context[line_end + 1 :]
    if heading == "## Candidate's notes":
        next_heading = body.find("\n## Transcript")
        if next_heading >= 0:
            body = body[:next_heading]
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("The notes are organised by") or line.startswith("#"):
            continue
        return line[:160]
    return ""


def _build_scripted_analysis(context: str) -> str:
    topic_line = ""
    for raw in context.splitlines():
        line = raw.strip()
        if line.startswith("Topic:"):
            topic_line = line
            break
    notes_line = _extract_section_line(context, "## Candidate's notes")
    transcript_line = _extract_section_line(context, "## Transcript")
    question_line = _extract_section_line(context, "## User's question")
    parts = ["Whiteboard diagram review."]
    if topic_line:
        parts.append(topic_line)
    if question_line:
        parts.append(f"Question: {question_line}")
    if notes_line:
        parts.append(f"Notes reference: {notes_line}")
    if transcript_line:
        parts.append(f"Transcript reference: {transcript_line}")
    parts.append("Missing pieces: add failure handling and replication details.")
    return "\n\n".join(parts)


class FakeDiagramAnalyzer:
    def __init__(
        self,
        *,
        response: str | None = None,
        delay_s: float = 0.0,
        fail_with: Exception | None = None,
        model_name: str = "fake-vlm",
        events: list[str] | None = None,
    ) -> None:
        self._response = response
        self._delay_s = delay_s
        self._fail_with = fail_with
        self.model_name = model_name
        self._events = events
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        if self._events is not None:
            self._events.append("analyzer.load")

    async def analyse(
        self,
        image_png: bytes,
        context: str,
        *,
        max_tokens: int = DIAGRAM_ANALYSIS_MAX_TOKENS,
    ) -> str:
        if self._events is not None:
            self._events.append("analyzer.analyse")
        self.calls.append(
            {
                "image_png": image_png,
                "context": context,
                "max_tokens": max_tokens,
            }
        )
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._fail_with is not None:
            raise self._fail_with
        if self._response is not None:
            return self._response
        return _build_scripted_analysis(context)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._events is not None:
            self._events.append("analyzer.close")


class DevFakeDiagramAnalyzer:
    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        model_name: str = "dev-fake-vlm",
    ) -> None:
        self._worker = GpuWorker(name="dev-vlm-worker")
        self._delay_s = delay_s
        self.model_name = model_name
        self._closed = False

    def _analyse_sync(self, image_png: bytes, context: str) -> str:
        if not image_png:
            raise ValueError("empty_image")
        return _build_scripted_analysis(context)

    async def analyse(
        self,
        image_png: bytes,
        context: str,
        *,
        max_tokens: int = DIAGRAM_ANALYSIS_MAX_TOKENS,
    ) -> str:
        del max_tokens
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        return await self._worker.run(self._analyse_sync, image_png, context)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._worker.close()
