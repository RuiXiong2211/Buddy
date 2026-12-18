import re
from collections.abc import Sequence

MAX_QUERY_CHARS = 500
MAX_QUERY_TOKENS = 32
DEFAULT_SNIPPET_CHARS = 180
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def extract_query_tokens(raw_query: str) -> list[str]:
    trimmed = raw_query.strip()[:MAX_QUERY_CHARS]
    if len(trimmed) < 2:
        return []
    tokens = _TOKEN_RE.findall(trimmed)
    return tokens[:MAX_QUERY_TOKENS]


def build_fts_query(raw_query: str) -> tuple[str, list[str]]:
    tokens = extract_query_tokens(raw_query)
    if not tokens:
        return "", []
    parts: list[str] = []
    last_idx = len(tokens) - 1
    for idx, token in enumerate(tokens):
        escaped = token.replace('"', '""')
        if idx == last_idx:
            parts.append(f'"{escaped}"*')
        else:
            parts.append(f'"{escaped}"')
    return " ".join(parts), tokens


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _find_match_spans(text: str, tokens: Sequence[str]) -> list[tuple[int, int]]:
    if not text or not tokens:
        return []
    spans: list[tuple[int, int]] = []
    last_idx = len(tokens) - 1
    for idx, token in enumerate(tokens):
        escaped = re.escape(token)
        if idx == last_idx:
            pattern = re.compile(rf"(?<![^\W_]){escaped}[^\W_]*", re.IGNORECASE | re.UNICODE)
        else:
            pattern = re.compile(rf"(?<![^\W_]){escaped}(?![^\W_])", re.IGNORECASE | re.UNICODE)
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end()))
    return _merge_spans(spans)


def build_snippet(
    text: str,
    tokens: Sequence[str],
    *,
    max_chars: int = DEFAULT_SNIPPET_CHARS,
) -> tuple[str, list[dict[str, int]]]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return "", []
    spans = _find_match_spans(cleaned, tokens)
    if len(cleaned) <= max_chars:
        return cleaned, [{"start": s, "end": e} for s, e in spans]
    first_start = spans[0][0] if spans else 0
    win_start = max(0, first_start - max_chars // 3)
    if win_start > 0:
        space = cleaned.find(" ", win_start)
        if space != -1 and space < first_start:
            win_start = space + 1
    win_end = min(len(cleaned), win_start + max_chars)
    if win_end < len(cleaned):
        space = cleaned.rfind(" ", win_start, win_end)
        if space > win_start + max_chars // 2:
            win_end = space
    prefix = "…" if win_start > 0 else ""
    suffix = "…" if win_end < len(cleaned) else ""
    snippet = f"{prefix}{cleaned[win_start:win_end]}{suffix}"
    offset = len(prefix) - win_start
    matches: list[dict[str, int]] = []
    for start, end in spans:
        if end <= win_start or start >= win_end:
            continue
        clipped_start = max(start, win_start) + offset
        clipped_end = min(end, win_end) + offset
        if clipped_end > clipped_start:
            matches.append({"start": clipped_start, "end": clipped_end})
    return snippet, matches
