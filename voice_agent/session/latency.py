import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _delta_ms(start_s: float | None, end_s: float | None) -> float | None:
    if start_s is None or end_s is None:
        return None
    return round((end_s - start_s) * 1000.0, 3)


@dataclass(slots=True)
class TurnLatencyRecord:
    turn_id: int
    session_id: str | None = None
    status: str = "unknown"
    opening: bool = False
    end_of_speech_s: float | None = None
    final_stt_done_s: float | None = None
    llm_first_token_s: float | None = None
    first_clause_ready_s: float | None = None
    tts_first_audio_s: float | None = None
    first_audio_down_sent_s: float | None = None

    @property
    def end_of_speech_to_first_audio_ms(self) -> float | None:
        return _delta_ms(self.end_of_speech_s, self.first_audio_down_sent_s)

    def mark_llm_first_token(self, now_s: float) -> None:
        if self.llm_first_token_s is None:
            self.llm_first_token_s = now_s

    def mark_first_clause(self, now_s: float) -> None:
        if self.first_clause_ready_s is None:
            self.first_clause_ready_s = now_s

    def mark_tts_first_audio(self, now_s: float) -> None:
        if self.tts_first_audio_s is None:
            self.tts_first_audio_s = now_s

    def mark_first_audio_down(self, now_s: float) -> None:
        if self.first_audio_down_sent_s is None:
            self.first_audio_down_sent_s = now_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "status": self.status,
            "opening": self.opening,
            "end_of_speech_s": self.end_of_speech_s,
            "final_stt_done_s": self.final_stt_done_s,
            "llm_first_token_s": self.llm_first_token_s,
            "first_clause_ready_s": self.first_clause_ready_s,
            "tts_first_audio_s": self.tts_first_audio_s,
            "first_audio_down_sent_s": self.first_audio_down_sent_s,
            "end_of_speech_to_first_audio_ms": self.end_of_speech_to_first_audio_ms,
            "stt_final_ms": _delta_ms(self.end_of_speech_s, self.final_stt_done_s),
            "llm_ttft_ms": _delta_ms(self.final_stt_done_s, self.llm_first_token_s),
            "first_clause_ms": _delta_ms(self.llm_first_token_s, self.first_clause_ready_s),
            "tts_first_chunk_ms": _delta_ms(self.first_clause_ready_s, self.tts_first_audio_s),
            "audio_send_ms": _delta_ms(self.tts_first_audio_s, self.first_audio_down_sent_s),
        }


class TurnLatencyLogger:
    def __init__(self, path: Path | None = None, *, session_id: str | None = None) -> None:
        self.path = path
        self.session_id = session_id
        self.records: list[TurnLatencyRecord] = []

    def record(self, rec: TurnLatencyRecord) -> None:
        if rec.session_id is None and self.session_id is not None:
            rec.session_id = self.session_id
        self.records.append(rec)
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.to_dict()) + "\n")
