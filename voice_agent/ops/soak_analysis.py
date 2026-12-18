import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Sample = Mapping[str, Any]

DEFAULT_EXPECTED_ERROR_CODES = frozenset({"low_power_mode"})


@dataclass(frozen=True, slots=True)
class Growth:
    key: str
    first_mean: float
    last_mean: float
    growth: float


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def _window_mean(samples: Sequence[Sample], key: str, start: float, end: float) -> float | None:
    values = [
        float(s[key]) for s in samples if s.get(key) is not None and start <= float(s["t"]) <= end
    ]
    return sum(values) / len(values) if values else None


def window_growth(samples: Sequence[Sample], key: str, window_s: float) -> Growth | None:
    if not samples or all(s.get(key) is None for s in samples):
        return None
    first_t = min(float(s["t"]) for s in samples)
    last_t = max(float(s["t"]) for s in samples)
    if last_t - first_t < 2 * window_s:
        raise ValueError(f"need at least {2 * window_s:.0f}s of samples for {key}")
    first = _window_mean(samples, key, first_t, first_t + window_s)
    last = _window_mean(samples, key, last_t - window_s, last_t)
    if first is None or last is None:
        return None
    return Growth(key=key, first_mean=first, last_mean=last, growth=last - first)


def unexpected_errors(
    codes: Sequence[str], expected: frozenset[str] = DEFAULT_EXPECTED_ERROR_CODES
) -> list[str]:
    return sorted({code for code in codes if code not in expected})


def evaluate(
    *,
    samples: Sequence[Sample],
    latencies_ms: Sequence[float],
    error_codes: Sequence[str],
    window_s: float,
    max_growth_mb: float,
    max_p95_ms: float,
    expected_errors: frozenset[str] = DEFAULT_EXPECTED_ERROR_CODES,
) -> list[str]:
    failures: list[str] = []
    for key in ("rss_mb", "mlx_active_mb"):
        growth = window_growth(samples, key, window_s)
        if growth is not None and growth.growth > max_growth_mb:
            failures.append(
                f"{key} grew {growth.growth:.0f} MB "
                f"({growth.first_mean:.0f} -> {growth.last_mean:.0f}), limit {max_growth_mb:.0f}"
            )
    p95 = percentile(latencies_ms, 95)
    if p95 is not None and p95 > max_p95_ms:
        failures.append(f"turn latency p95 {p95:.0f} ms exceeds {max_p95_ms:.0f} ms")
    if not latencies_ms:
        failures.append("no turn latencies were recorded")
    bad = unexpected_errors(error_codes, expected_errors)
    if bad:
        failures.append(f"unexpected websocket errors: {', '.join(bad)}")
    return failures
