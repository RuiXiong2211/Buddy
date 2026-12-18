import re
from collections.abc import Sequence

from voice_agent.topics.curated import resolve_pool_key

MAX_USED_TOPICS_IN_PROMPT = 50
MAX_TOPIC_CHARS = 120

SYSTEM_PROMPTS: dict[str, str] = {
    "system_design": (
        "You generate one realistic system design interview topic, 3 to 8 words "
        "(for example: Design a distributed rate limiter). "
        "Output only the topic on one line with no quotes, numbering, or explanation."
    ),
    "tm_standard": (
        "You generate one engaging Toastmasters prepared speech title or prompt "
        "(for a 5 to 7 minute speech), 3 to 10 words. "
        "Output only the title on one line with no quotes, numbering, or explanation."
    ),
    "tm_topics": (
        "You generate one short Toastmasters Table Topics impromptu question "
        "(for a 1 to 2 minute response), under 15 words. "
        "Output only the question on one line with no quotes, numbering, or explanation."
    ),
}

ANGLE_SEEDS: dict[str, tuple[str, ...]] = {
    "system_design": (
        "backpressure",
        "multi-region",
        "auditability",
        "offline-first",
        "fan-out",
        "fairness",
        "observability",
        "edge-compute",
        "consistency",
        "scheduling",
        "streaming",
        "deduplication",
        "zero-downtime",
        "disaster-recovery",
        "telemetry",
        "rate-shaping",
    ),
    "tm_standard": (
        "turning-point",
        "everyday-ritual",
        "unexpected-mentor",
        "quiet-courage",
        "craftsmanship",
        "second-chance",
        "perspective-shift",
        "community",
        "humility",
        "resilience",
        "curiosity",
        "simplicity",
        "gratitude",
        "listening",
        "patience",
        "wonder",
    ),
    "tm_topics": (
        "nostalgia",
        "surprise",
        "curiosity",
        "tradeoff",
        "imagination",
        "gratitude",
        "adventure",
        "everyday-magic",
        "friendship",
        "invention",
        "hometown",
        "season",
        "tradition",
        "detour",
        "laughter",
        "discovery",
    ),
}

_NUMBERING_RE = re.compile(r"^(?:\d+[.)]\s*|[-*•]\s+)")
_PREFIX_RE = re.compile(
    r"^(?:table\s+topics|topic|title|prompt|question)\s*:\s*",
    re.IGNORECASE,
)
_QUOTE_CHARS = "\"'`\u201c\u201d\u2018\u2019"
_TRAILING_PUNCT_RE = re.compile(r"[.,;:!?]+$")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_generated_topic(raw: str) -> str:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return ""
    text = lines[0]
    for _ in range(3):
        prev = text
        text = _NUMBERING_RE.sub("", text).strip()
        text = text.strip(_QUOTE_CHARS).strip()
        text = _PREFIX_RE.sub("", text).strip()
        text = text.strip(_QUOTE_CHARS).strip()
        if text == prev:
            break
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _TRAILING_PUNCT_RE.sub("", text).strip()
    text = text.strip(_QUOTE_CHARS).strip()
    if len(text) > MAX_TOPIC_CHARS:
        text = text[:MAX_TOPIC_CHARS].rstrip()
    return text


def build_topic_messages(
    *,
    mode: str,
    preset: str | None = None,
    angle: str,
    theme: str | None = None,
    suggestion: str | None = None,
    used_topics: Sequence[str] = (),
) -> list[dict[str, str]]:
    pool_key = resolve_pool_key(mode, preset)
    system_prompt = SYSTEM_PROMPTS[pool_key]
    parts: list[str] = [f"Creative angle to inspire variety: {angle}."]
    cleaned_theme = (theme or "").strip()
    if cleaned_theme:
        parts.append(f"Theme to focus on: {cleaned_theme}.")
    cleaned_suggestion = (suggestion or "").strip()
    if cleaned_suggestion:
        parts.append(f"Use this idea as inspiration without repeating it: {cleaned_suggestion}.")
    recent_used = [t.strip() for t in used_topics if t.strip()][:MAX_USED_TOPICS_IN_PROMPT]
    if recent_used:
        bullets = "\n".join(f"- {item}" for item in recent_used)
        parts.append(f"Do not repeat or paraphrase any of these used topics:\n{bullets}")
    parts.append("Write one fresh topic now.")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


_SCRIPTED_FAKE_TOPICS: dict[str, tuple[str, ...]] = {
    "system_design": (
        "Design a distributed rate limiter",
        "Design a global payment ledger",
        "Design a collaborative document editor",
        "Design a multi-region notification service",
        "Design a real-time metrics ingestion pipeline",
        "Design a scalable chat and presence backend",
    ),
    "tm_standard": (
        "Why small habits outlast big resolutions",
        "What a missed train taught me about patience",
        "The quiet power of listening without fixing",
        "Turning unexpected setbacks into momentum",
        "How clear writing sharpens clear thinking",
        "The courage to ask a simple question",
    ),
    "tm_topics": (
        "What everyday object could you not live without",
        "If you had an extra hour each morning how would you spend it",
        "Describe a meal that immediately reminds you of home",
        "What skill would you love to master overnight",
        "Tell us about a small kindness you still remember",
        "Which season of the year best matches your personality",
    ),
}


def scripted_fake_topic(
    messages: Sequence[dict[str, str]] | Sequence[object],
    index: int,
) -> str | None:
    system_parts: list[str] = []
    user_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content", "")
        if not isinstance(content, str):
            continue
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            user_parts.append(content)
    system = " ".join(system_parts)
    if "Table Topics" in system:
        pool_key = "tm_topics"
    elif "Toastmasters" in system:
        pool_key = "tm_standard"
    elif "system design interview topic" in system:
        pool_key = "system_design"
    else:
        return None
    for line in "\n".join(user_parts).splitlines():
        if line.startswith("Theme to focus on:"):
            theme = line.removeprefix("Theme to focus on:").strip().rstrip(".")
            if theme:
                if pool_key == "system_design":
                    return f"Design a {theme} architecture variant {index + 1}"
                if pool_key == "tm_topics":
                    return f"How has {theme} shaped your week perspective {index + 1}"
                return f"What {theme} taught me lesson {index + 1}"
    pool = _SCRIPTED_FAKE_TOPICS[pool_key]
    return pool[index % len(pool)]
