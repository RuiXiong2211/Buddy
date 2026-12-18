import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

HESITATION_FILLERS: tuple[str, ...] = ("um", "uh", "er", "ah", "erm", "hmm")
DISCOURSE_FILLERS: tuple[str, ...] = (
    "you know",
    "i mean",
    "sort of",
    "kind of",
    "basically",
    "literally",
)
LONG_PAUSE_THRESHOLD_MS = 2000
OVERTIME_GRACE_S = 30

PRESET_WINDOWS: dict[str, tuple[int, int]] = {
    "tm_topics": (60, 120),
    "tm_standard": (300, 420),
}
PRESET_THRESHOLDS: dict[str, dict[str, int]] = {
    "tm_topics": {"green": 60, "yellow": 90, "red": 120, "overtime": 150},
    "tm_standard": {"green": 300, "yellow": 360, "red": 420, "overtime": 450},
}
DEFAULT_WINDOW: tuple[int, int] = (300, 420)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019][A-Za-z0-9]+)*")
_FILLER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        phrase,
        re.compile(r"\b" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"\b"),
    )
    for phrase in (*HESITATION_FILLERS, *DISCOURSE_FILLERS)
)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def resolve_target_window(
    mode_config: Mapping[str, Any] | None = None,
    default_mode_config: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    cfg = mode_config or {}
    defaults = default_mode_config or {}
    min_s = _positive_int(cfg.get("target_min_s"))
    max_s = _positive_int(cfg.get("target_max_s"))
    if min_s is not None and max_s is not None and min_s <= max_s:
        return {"min_s": min_s, "max_s": max_s}
    preset = cfg.get("preset")
    if isinstance(preset, str) and preset in PRESET_WINDOWS:
        p_min, p_max = PRESET_WINDOWS[preset]
        return {"min_s": p_min, "max_s": p_max}
    d_min = _positive_int(defaults.get("target_min_s"))
    d_max = _positive_int(defaults.get("target_max_s"))
    if d_min is not None and d_max is not None and d_min <= d_max:
        return {"min_s": d_min, "max_s": d_max}
    return {"min_s": DEFAULT_WINDOW[0], "max_s": DEFAULT_WINDOW[1]}


def resolve_target_thresholds(
    mode_config: Mapping[str, Any] | None = None,
    default_mode_config: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    cfg = mode_config or {}
    defaults = default_mode_config or {}
    window = resolve_target_window(cfg, defaults)
    min_s, max_s = window["min_s"], window["max_s"]
    mid_s = _positive_int(cfg.get("target_mid_s"))
    if mid_s is None or not (min_s <= mid_s <= max_s):
        preset = cfg.get("preset")
        if isinstance(preset, str) and preset in PRESET_THRESHOLDS:
            p_mid = PRESET_THRESHOLDS[preset]["yellow"]
            mid_s = p_mid if min_s <= p_mid <= max_s else (min_s + max_s) // 2
        else:
            d_mid = _positive_int(defaults.get("target_mid_s"))
            mid_s = d_mid if d_mid is not None and min_s <= d_mid <= max_s else (min_s + max_s) // 2
    return {
        "green": min_s,
        "yellow": mid_s,
        "red": max_s,
        "overtime": max_s + OVERTIME_GRACE_S,
    }


def classify_window(
    duration_s: float, window: Mapping[str, int]
) -> Literal["under", "within", "over"]:
    if duration_s < window["min_s"]:
        return "under"
    if duration_s > window["max_s"]:
        return "over"
    return "within"


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def count_fillers(text: str) -> dict[str, int]:
    lowered = text.lower()
    counts: dict[str, int] = {}
    for phrase, pattern in _FILLER_PATTERNS:
        hits = len(pattern.findall(lowered))
        if hits > 0:
            counts[phrase] = hits
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _extract_timing_pair(item: Any) -> tuple[int, int] | None:
    if isinstance(item, Mapping):
        s_ms = item.get("s_ms")
        e_ms = item.get("e_ms")
    else:
        s_ms = getattr(item, "s_ms", None)
        e_ms = getattr(item, "e_ms", None)
    if (
        isinstance(s_ms, int)
        and not isinstance(s_ms, bool)
        and isinstance(e_ms, int)
        and not isinstance(e_ms, bool)
    ):
        return s_ms, e_ms
    return None


def count_long_pauses(
    word_timings: Sequence[Any] | None,
    *,
    threshold_ms: int = LONG_PAUSE_THRESHOLD_MS,
) -> tuple[int | None, bool]:
    if not word_timings:
        return None, False
    pairs: list[tuple[int, int]] = []
    for item in word_timings:
        pair = _extract_timing_pair(item)
        if pair is not None:
            pairs.append(pair)
    if not pairs:
        return None, False
    pauses = 0
    for idx in range(1, len(pairs)):
        gap_ms = pairs[idx][0] - pairs[idx - 1][1]
        if gap_ms >= threshold_ms:
            pauses += 1
    return pauses, True


def _non_neg_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _extract_reliable_word_pairs(
    raw_timings: Any, at_ms: int, end_ms: int
) -> list[tuple[int, int]]:
    if not isinstance(raw_timings, Sequence) or isinstance(raw_timings, str | bytes):
        return []
    pairs: list[tuple[int, int]] = []
    for item in raw_timings:
        pair = _extract_timing_pair(item)
        if pair is None or pair[0] < 0 or pair[1] < pair[0]:
            return []
        if pairs and pair[0] < pairs[-1][0]:
            return []
        pairs.append(pair)
    if len(pairs) < 2:
        return []
    if pairs[-1][1] <= pairs[0][0]:
        return []
    if pairs[0][0] < max(0, at_ms - 500) or pairs[-1][1] > end_ms + 1500:
        return []
    return pairs


def _extract_user_entries(
    utterances: Sequence[Any],
) -> list[tuple[str, int | None, int | None, Any]]:
    entries: list[tuple[str, int | None, int | None, Any]] = []
    for item in utterances:
        if isinstance(item, Mapping):
            speaker = item.get("speaker")
            text = item.get("text")
            at_ms = _non_neg_int(item.get("at_ms"))
            end_ms = _non_neg_int(item.get("end_ms"))
            wt = item.get("word_timings")
        else:
            speaker = getattr(item, "speaker", None)
            text = getattr(item, "text", None)
            at_ms = _non_neg_int(getattr(item, "at_ms", None))
            end_ms = _non_neg_int(getattr(item, "end_ms", None))
            wt = getattr(item, "word_timings", None)
        if speaker == "user" and isinstance(text, str) and text.strip():
            entries.append((text.strip(), at_ms, end_ms, wt))
    return entries


def measure_pauses(
    utterances: Sequence[Any],
    active_duration_ms: int,
    *,
    word_timings: Sequence[Any] | None = None,
    threshold_ms: int = LONG_PAUSE_THRESHOLD_MS,
) -> dict[str, Any]:
    dur_ms = max(0, active_duration_ms)
    if word_timings:
        pairs = [p for item in word_timings if (p := _extract_timing_pair(item)) is not None]
        if pairs:
            positions = [
                pairs[idx - 1][1]
                for idx in range(1, len(pairs))
                if pairs[idx][0] - pairs[idx - 1][1] >= threshold_ms
            ]
            lead_in_s = round(max(0, pairs[0][0]) / 1000.0, 1) if dur_ms > 0 else None
            trailing_s = round(max(0, dur_ms - pairs[-1][1]) / 1000.0, 1) if dur_ms > 0 else None
            return {
                "long_pauses": len(positions),
                "pauses_measured": True,
                "pause_positions_ms": positions,
                "lead_in_s": lead_in_s,
                "trailing_s": trailing_s,
            }
    entries = _extract_user_entries(utterances)
    if not entries or not all(
        at is not None and end is not None and end >= at for _, at, end, _ in entries
    ):
        return {
            "long_pauses": None,
            "pauses_measured": False,
            "pause_positions_ms": [],
            "lead_in_s": None,
            "trailing_s": None,
        }
    timed = sorted(
        (
            (int(at), int(end), wt)
            for _, at, end, wt in entries
            if at is not None and end is not None
        ),
        key=lambda item: item[0],
    )
    positions: list[int] = []
    for idx in range(1, len(timed)):
        prev_end = timed[idx - 1][1]
        curr_start = timed[idx][0]
        if curr_start - prev_end >= threshold_ms:
            positions.append(prev_end)
    for at_ms, end_ms, raw_wt in timed:
        word_pairs = _extract_reliable_word_pairs(raw_wt, at_ms, end_ms)
        for idx in range(1, len(word_pairs)):
            if word_pairs[idx][0] - word_pairs[idx - 1][1] >= threshold_ms:
                positions.append(word_pairs[idx - 1][1])
    positions.sort()
    lead_in_s = round(max(0, timed[0][0]) / 1000.0, 1)
    trailing_s = round(max(0, dur_ms - timed[-1][1]) / 1000.0, 1)
    return {
        "long_pauses": len(positions),
        "pauses_measured": True,
        "pause_positions_ms": positions,
        "lead_in_s": lead_in_s,
        "trailing_s": trailing_s,
    }


def compute_delivery_metrics(
    utterances: Sequence[Any],
    active_duration_ms: int,
    *,
    mode_config: Mapping[str, Any] | None = None,
    default_mode_config: Mapping[str, Any] | None = None,
    word_timings: Sequence[Any] | None = None,
    pause_threshold_ms: int = LONG_PAUSE_THRESHOLD_MS,
) -> dict[str, Any]:
    duration_s = round(max(0, active_duration_ms) / 1000.0, 1)
    window = resolve_target_window(mode_config, default_mode_config)
    within_window = classify_window(duration_s, window)
    combined = " ".join(text for text, _, _, _ in _extract_user_entries(utterances))
    total_words = count_words(combined)
    minutes = duration_s / 60.0
    wpm = round(total_words / minutes, 1) if minutes > 0.0 and total_words > 0 else 0.0
    filler_counts = count_fillers(combined)
    filler_total = sum(filler_counts.values())
    filler_per_min = round(filler_total / minutes, 1) if minutes > 0.0 and filler_total > 0 else 0.0
    pause_data = measure_pauses(
        utterances,
        active_duration_ms,
        word_timings=word_timings,
        threshold_ms=pause_threshold_ms,
    )
    return {
        "duration_s": duration_s,
        "target_window": window,
        "within_window": within_window,
        "total_words": total_words,
        "words_per_minute": wpm,
        "filler_counts": filler_counts,
        "filler_total": filler_total,
        "filler_per_minute": filler_per_min,
        "long_pauses": pause_data["long_pauses"],
        "pauses_measured": pause_data["pauses_measured"],
        "pause_positions_ms": pause_data["pause_positions_ms"],
        "lead_in_s": pause_data["lead_in_s"],
        "trailing_s": pause_data["trailing_s"],
    }
