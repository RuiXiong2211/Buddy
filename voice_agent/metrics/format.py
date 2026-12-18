from collections.abc import Mapping, Sequence
from typing import Any

LARGE_LEAD_IN_SECONDS = 10.0
LARGE_LEAD_IN_FRACTION = 0.25

METRICS_PLAIN_LANGUAGE_RULE = (
    "Never mention internal metric field names or underscores. "
    "State counts positively and never use double negatives "
    '(for example, say "no filler words" or "only 1 filler word", '
    'never "absence of zero filler words"). '
    "Whenever you mention pace or rhythm while silence before starting is large, "
    "state in that same sentence that it includes the silence before starting, "
    "or do not praise pace."
)
WRITTEN_NUMBERS_RULE = (
    "Write numbers as digits with units (for example, 28 seconds, 88 words per minute); "
    "do not spell numbers out as words."
)
SPOKEN_NUMBERS_RULE = (
    "Spell numbers and units out in words for speech "
    "(for example, twenty-eight seconds, eighty-eight words per minute)."
)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _fmt_number(value: float) -> str:
    rounded = round(value, 1)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.1f}"


def _fmt_clock(seconds: float) -> str:
    total_s = max(0, int(round(seconds)))
    minutes, secs = divmod(total_s, 60)
    return f"{minutes}:{secs:02d}"


def is_large_lead_in(metrics: Mapping[str, Any]) -> bool:
    lead_in_s = _as_float(metrics.get("lead_in_s"))
    if lead_in_s is None or lead_in_s <= 0.0:
        return False
    if lead_in_s > LARGE_LEAD_IN_SECONDS:
        return True
    duration_s = _as_float(metrics.get("duration_s"))
    return bool(
        duration_s is not None
        and duration_s > 0.0
        and lead_in_s > duration_s * LARGE_LEAD_IN_FRACTION
    )


def _format_speaking_time(metrics: Mapping[str, Any]) -> str | None:
    duration_s = _as_float(metrics.get("duration_s"))
    if duration_s is None:
        return None
    line = f"Speaking time: {_fmt_clock(duration_s)}"
    window = metrics.get("target_window")
    within = metrics.get("within_window")
    if isinstance(window, Mapping):
        min_s = _as_float(window.get("min_s"))
        max_s = _as_float(window.get("max_s"))
        if min_s is not None and max_s is not None:
            status = (
                f"{within} target "
                if isinstance(within, str) and within in ("under", "within", "over")
                else "target "
            )
            line += f" ({status}{_fmt_clock(min_s)} to {_fmt_clock(max_s)})"
    return line


def _format_fillers(metrics: Mapping[str, Any]) -> str | None:
    total = _as_int(metrics.get("filler_total"))
    per_min = _as_float(metrics.get("filler_per_minute"))
    if total is None and per_min is None:
        return None
    total_str = str(total if total is not None else 0)
    rate_part = f"{_fmt_number(per_min)} per minute" if per_min is not None else ""
    counts = metrics.get("filler_counts")
    breakdown = ""
    if isinstance(counts, Mapping) and counts:
        parts = [f"{word} ({count})" for word, count in counts.items()]
        breakdown = ", ".join(parts)
    details = "; ".join(part for part in (rate_part, breakdown) if part)
    if details:
        return f"Filler words: {total_str} ({details})"
    return f"Filler words: {total_str}"


def _format_pauses(metrics: Mapping[str, Any]) -> str | None:
    measured = metrics.get("pauses_measured")
    long_pauses = _as_int(metrics.get("long_pauses"))
    if measured is False or long_pauses is None:
        if "pauses_measured" in metrics or "long_pauses" in metrics:
            return "Long pauses (2 s or more): not measured"
        return None
    if long_pauses == 0:
        return "Long pauses (2 s or more): 0"
    raw_positions = metrics.get("pause_positions_ms")
    pos_labels: list[str] = []
    if isinstance(raw_positions, Sequence) and not isinstance(raw_positions, str | bytes):
        for pos in raw_positions:
            pos_ms = _as_int(pos)
            if pos_ms is not None and pos_ms >= 0:
                pos_labels.append(_fmt_clock(pos_ms / 1000.0))
    if pos_labels:
        return f"Long pauses (2 s or more): {long_pauses}, at {', '.join(pos_labels)}"
    return f"Long pauses (2 s or more): {long_pauses}"


def format_delivery_metrics_for_prompt(metrics: Mapping[str, Any] | None) -> str:
    if not isinstance(metrics, Mapping) or not metrics:
        return "No delivery metrics recorded."
    lines: list[str] = []
    speaking_line = _format_speaking_time(metrics)
    if speaking_line is not None:
        lines.append(speaking_line)
    total_words = _as_int(metrics.get("total_words"))
    if total_words is not None:
        lines.append(f"Words: {total_words}")
    wpm = _as_float(metrics.get("words_per_minute"))
    if wpm is not None:
        lines.append(
            f"Pace: {_fmt_number(wpm)} words per minute over the whole speech, silence included"
        )
    filler_line = _format_fillers(metrics)
    if filler_line is not None:
        lines.append(filler_line)
    pause_line = _format_pauses(metrics)
    if pause_line is not None:
        lines.append(pause_line)
    lead_in_s = _as_float(metrics.get("lead_in_s"))
    if lead_in_s is not None:
        lines.append(f"Silence before starting: {_fmt_number(lead_in_s)} s")
    trailing_s = _as_float(metrics.get("trailing_s"))
    if trailing_s is not None:
        lines.append(f"Silence after finishing: {_fmt_number(trailing_s)} s")
    if is_large_lead_in(metrics) and lead_in_s is not None:
        duration_s = _as_float(metrics.get("duration_s"))
        pct_note = ""
        if duration_s is not None and duration_s > 0.0:
            pct = int(round((lead_in_s / duration_s) * 100.0))
            pct_note = f" ({pct}% of the speech)"
        lead_in_str = _fmt_number(lead_in_s)
        lines.append(
            f"Pacing note: silence before starting was {lead_in_str} s{pct_note}. "
            f"Whenever you mention pace or rhythm, state in that same sentence that it includes "
            f"{lead_in_str} seconds of silence before starting, or do not praise pace."
        )
    if not lines:
        return "No delivery metrics recorded."
    return "\n".join(lines)
