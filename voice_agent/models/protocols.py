import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True, slots=True)
class WordTiming:
    w: str
    s_ms: int
    e_ms: int


@dataclass(frozen=True, slots=True)
class StreamingPartial:
    text: str
    word_timings: tuple[WordTiming, ...] = ()


@dataclass(frozen=True, slots=True)
class ChatDelta:
    kind: Literal["thinking", "answer"]
    text: str


class VAD(Protocol):
    def speech_probability(self, pcm_16k: bytes) -> float: ...

    def reset(self) -> None: ...


class StreamingSTT(Protocol):
    async def feed(self, pcm_16k: bytes, session_ms: int) -> StreamingPartial: ...

    async def finalize(self) -> StreamingPartial: ...

    async def reset(self) -> None: ...


class FinalSTT(Protocol):
    async def transcribe(self, pcm_16k: bytes, hotwords: tuple[str, ...] = ()) -> str: ...


class LLM(Protocol):
    def render(self, messages: Sequence[Mapping[str, str]]) -> str: ...

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[str]: ...

    def chat_stream(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        thinking: bool = True,
        max_thinking_tokens: int = 2048,
        max_tokens: int = 1200,
        temperature: float | None = None,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[ChatDelta]: ...

    async def checkpoint(self) -> Any: ...

    async def restore(self, checkpoint: Any) -> None: ...

    async def prefill(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None: ...

    async def reset(self) -> None: ...


class TTS(Protocol):
    def synthesize(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]: ...


class DiagramAnalyzer(Protocol):
    async def analyse(
        self,
        image_png: bytes,
        context: str,
        *,
        max_tokens: int = 700,
    ) -> str: ...
