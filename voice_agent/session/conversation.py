from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from voice_agent.models.protocols import WordTiming
from voice_agent.session.rehydrate import with_context_summary, with_trim_note
from voice_agent.session.summary import ContextSummary


@dataclass(frozen=True, slots=True)
class UtteranceTiming:
    at_ms: int | None = None
    end_ms: int | None = None
    word_timings: tuple[WordTiming, ...] = ()


@dataclass(frozen=True, slots=True)
class Utterance:
    turn_id: int
    speaker: Literal["user", "agent"]
    status: Literal["final", "interrupted"]
    text: str
    played_ms: int | None = None
    at_ms: int | None = None
    end_ms: int | None = None
    word_timings: tuple[WordTiming, ...] = ()


def _strict_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def parse_word_timings(raw: Any) -> tuple[WordTiming, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return ()
    result: list[WordTiming] = []
    for item in raw:
        if isinstance(item, WordTiming):
            if item.s_ms >= 0 and item.e_ms >= item.s_ms:
                result.append(item)
            continue
        if not isinstance(item, Mapping):
            continue
        w = item.get("w")
        s_ms = _strict_int(item.get("s_ms"))
        e_ms = _strict_int(item.get("e_ms"))
        if isinstance(w, str) and s_ms is not None and e_ms is not None and 0 <= s_ms <= e_ms:
            result.append(WordTiming(w=w, s_ms=s_ms, e_ms=e_ms))
    return tuple(result)


def serialize_word_timings(timings: Sequence[WordTiming]) -> list[dict[str, Any]]:
    return [{"w": item.w, "s_ms": item.s_ms, "e_ms": item.e_ms} for item in timings]


def render_message(role: str, content: str) -> str:
    return f"{role}: {content}\n"


def render_messages(messages: Sequence[Mapping[str, str]]) -> str:
    return "".join(render_message(m["role"], m["content"]) for m in messages)


def render_history(system_prompt: str, history: Sequence[Mapping[str, str]]) -> str:
    return render_messages([{"role": "system", "content": system_prompt}, *history])


class Conversation:
    def __init__(
        self,
        *,
        system_prompt: str,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        render: Callable[[Sequence[Mapping[str, str]]], str] = render_messages,
    ) -> None:
        self._base_system_prompt = system_prompt
        self._emit = emit
        self._render = render
        self._history: list[dict[str, str]] = []
        self._utterances: list[Utterance] = []
        self._context_summary: ContextSummary | None = None
        self._trimmed_fallback = False
        self._history_start = 0

    @property
    def base_system_prompt(self) -> str:
        return self._base_system_prompt

    @property
    def system_prompt(self) -> str:
        if self._context_summary is not None:
            return with_context_summary(self._base_system_prompt, self._context_summary.text)
        if self._trimmed_fallback:
            return with_trim_note(self._base_system_prompt)
        return self._base_system_prompt

    @property
    def context_summary(self) -> ContextSummary | None:
        return self._context_summary

    @property
    def history_start(self) -> int:
        return self._history_start

    @property
    def trimmed_fallback(self) -> bool:
        return self._trimmed_fallback

    def utterance_dicts(self) -> list[dict[str, Any]]:
        return [{"speaker": u.speaker, "text": u.text} for u in self._utterances]

    def _rebuild_history(self) -> None:
        self._history = [
            {"role": "user" if u.speaker == "user" else "assistant", "content": u.text}
            for u in self._utterances[self._history_start :]
            if u.text
        ]

    def apply_summary(self, summary: ContextSummary) -> bool:
        if summary.through_turn <= 0 or summary.through_turn > len(self._utterances):
            return False
        self._context_summary = summary
        self._trimmed_fallback = False
        self._history_start = summary.through_turn
        self._rebuild_history()
        return True

    def apply_trim_fallback(self, history_start: int) -> bool:
        clamped = max(self._history_start, min(history_start, len(self._utterances)))
        if clamped <= 0:
            return False
        if self._context_summary is not None and self._context_summary.through_turn != clamped:
            self._context_summary = None
        self._trimmed_fallback = self._context_summary is None
        self._history_start = clamped
        self._rebuild_history()
        return True

    @property
    def history(self) -> list[dict[str, str]]:
        return [dict(item) for item in self._history]

    @property
    def utterances(self) -> list[Utterance]:
        return list(self._utterances)

    @property
    def history_len(self) -> int:
        return len(self._history)

    def last_role(self) -> str | None:
        return self._history[-1]["role"] if self._history else None

    def rendered(self, history_limit: int | None = None) -> str:
        items = self._history if history_limit is None else self._history[:history_limit]
        return self._render([{"role": "system", "content": self.system_prompt}, *items])

    def build_prompt_messages(
        self,
        *,
        wrap_up_instruction: str | None = None,
        ephemeral_user_message: str | None = None,
    ) -> list[dict[str, str]]:
        msgs = [{"role": "system", "content": self.system_prompt}]
        msgs.extend(dict(item) for item in self._history)
        if ephemeral_user_message is not None:
            msgs.append({"role": "user", "content": ephemeral_user_message})
        if wrap_up_instruction is not None and len(msgs) > 1 and msgs[-1]["role"] == "user":
            msgs[-1] = {
                "role": "user",
                "content": f"{msgs[-1]['content']}\n{wrap_up_instruction}",
            }
        return msgs

    def restore(
        self,
        turns: Sequence[Mapping[str, Any]],
        *,
        history_start: int = 0,
        context_summary: ContextSummary | None = None,
        trimmed_fallback: bool = False,
    ) -> None:
        for turn in turns:
            text = str(turn.get("text", "")).strip()
            is_user = turn.get("speaker") == "user"
            if is_user and not text:
                continue
            status = "interrupted" if turn.get("status") == "interrupted" else "final"
            played = turn.get("played_ms")
            at_ms = _strict_int(turn.get("at_ms"))
            end_ms = _strict_int(turn.get("end_ms"))
            wt = parse_word_timings(turn.get("word_timings")) if is_user else ()
            self._utterances.append(
                Utterance(
                    turn_id=int(turn.get("turn_id") or 0),
                    speaker="user" if is_user else "agent",
                    status="final" if is_user else status,
                    text=text,
                    played_ms=None if is_user or not isinstance(played, int) else played,
                    at_ms=max(0, at_ms) if is_user and at_ms is not None else None,
                    end_ms=max(0, end_ms) if is_user and end_ms is not None else None,
                    word_timings=wt,
                )
            )
        self._history_start = max(0, min(history_start, len(self._utterances)))
        if context_summary is not None and context_summary.through_turn == self._history_start:
            self._context_summary = context_summary
            self._trimmed_fallback = False
        else:
            self._context_summary = None
            self._trimmed_fallback = trimmed_fallback
        self._rebuild_history()

    async def commit_user(
        self,
        text: str,
        *,
        turn_id: int,
        emit_event: bool = True,
        timing: UtteranceTiming | None = None,
    ) -> Utterance | None:
        cleaned = text.strip()
        if not cleaned:
            return None
        at_ms = None if timing is None or timing.at_ms is None else max(0, timing.at_ms)
        end_ms = None if timing is None or timing.end_ms is None else max(0, timing.end_ms)
        if at_ms is not None and end_ms is not None and end_ms < at_ms:
            end_ms = at_ms
        wt = parse_word_timings(timing.word_timings) if timing is not None else ()
        self._history.append({"role": "user", "content": cleaned})
        utt = Utterance(
            turn_id=turn_id,
            speaker="user",
            status="final",
            text=cleaned,
            at_ms=at_ms,
            end_ms=end_ms,
            word_timings=wt,
        )
        self._utterances.append(utt)
        if emit_event:
            event: dict[str, Any] = {
                "type": "transcript.final",
                "turn_id": turn_id,
                "speaker": "user",
                "status": "final",
                "text": cleaned,
            }
            if at_ms is not None:
                event["session_start_ms"] = at_ms
            if end_ms is not None:
                event["session_end_ms"] = end_ms
            if wt:
                event["word_timings"] = serialize_word_timings(wt)
            await self._emit(event)
        return utt

    async def commit_agent(
        self,
        text: str,
        *,
        turn_id: int,
        status: Literal["final", "interrupted"],
        played_ms: int,
        emit_event: bool = True,
    ) -> Utterance | None:
        cleaned = text.strip()
        if not cleaned and played_ms <= 0:
            return None
        if cleaned:
            self._history.append({"role": "assistant", "content": cleaned})
        utt = Utterance(
            turn_id=turn_id,
            speaker="agent",
            status=status,
            text=cleaned,
            played_ms=played_ms,
        )
        self._utterances.append(utt)
        if emit_event:
            await self._emit(
                {
                    "type": "transcript.final",
                    "turn_id": turn_id,
                    "speaker": "agent",
                    "status": status,
                    "text": cleaned,
                    "played_ms": played_ms,
                }
            )
        return utt
