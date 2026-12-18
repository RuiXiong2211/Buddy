import re
from collections.abc import Iterable, Mapping
from typing import Any

from voice_agent.storage.sessions import SessionStore

REPEAT_JACCARD_THRESHOLD = 0.8

_LEADING_PREFIX_RE = re.compile(r"^(?:table\s+topics|topic)\s*:\s*", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_topic(topic: str) -> str:
    stripped = topic.strip()
    without_prefix = _LEADING_PREFIX_RE.sub("", stripped)
    lowered = without_prefix.lower()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def topic_word_set(normalized: str) -> frozenset[str]:
    if not normalized:
        return frozenset()
    return frozenset(word for word in normalized.split(" ") if word)


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


def is_topic_repeat(candidate: str, existing: str) -> bool:
    norm_candidate = normalize_topic(candidate)
    norm_existing = normalize_topic(existing)
    if not norm_candidate or not norm_existing:
        return False
    if norm_candidate == norm_existing:
        return True
    similarity = jaccard_similarity(
        topic_word_set(norm_candidate),
        topic_word_set(norm_existing),
    )
    return similarity >= REPEAT_JACCARD_THRESHOLD


def find_repeat_in_records(
    candidate: str,
    records: Iterable[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not normalize_topic(candidate):
        return None
    for record in records:
        title = record.get("title")
        if isinstance(title, str) and is_topic_repeat(candidate, title):
            return {
                "session_id": str(record.get("id", "")),
                "matched_title": title,
                "started_at": str(record.get("started_at", "")),
            }
        raw_topic = record.get("topic")
        if isinstance(raw_topic, str) and raw_topic and is_topic_repeat(candidate, raw_topic):
            return {
                "session_id": str(record.get("id", "")),
                "matched_title": title if isinstance(title, str) and title else raw_topic,
                "started_at": str(record.get("started_at", "")),
            }
    return None


def list_used_sessions(store: SessionStore, mode: str) -> list[dict[str, Any]]:
    return store.list_sessions(mode=mode)


def list_used_topics(store: SessionStore, mode: str, *, limit: int | None = None) -> list[str]:
    sessions = list_used_sessions(store, mode)
    topics = [
        item["title"]
        for item in sessions
        if isinstance(item.get("title"), str) and item["title"].strip()
    ]
    if limit is not None:
        return topics[:limit]
    return topics


def find_used_topic_match(
    store: SessionStore,
    mode: str,
    candidate: str,
) -> dict[str, Any] | None:
    sessions = list_used_sessions(store, mode)
    return find_repeat_in_records(candidate, sessions)
