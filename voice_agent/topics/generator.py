import asyncio
import random
from collections.abc import Sequence

from voice_agent.models.protocols import LLM
from voice_agent.topics.curated import resolve_pool_key
from voice_agent.topics.prompts import ANGLE_SEEDS, build_topic_messages, clean_generated_topic
from voice_agent.topics.repeat import is_topic_repeat

TOPIC_MAX_TOKENS = 40
MAX_REGENERATIONS = 3
TOPIC_TEMP_MIN = 0.65
TOPIC_TEMP_MAX = 0.90
GENERATION_FAILED_MESSAGE = "Couldn't write a new topic, try again or type one"


class TopicGenerationError(RuntimeError):
    pass


def _pick_angle(pool_key: str, used_angles: set[str], rng: random.Random) -> str:
    seeds = ANGLE_SEEDS[pool_key]
    remaining = [seed for seed in seeds if seed not in used_angles]
    choices = remaining or list(seeds)
    picked = rng.choice(choices)
    used_angles.add(picked)
    return picked


def _matches_any(candidate: str, existing: Sequence[str]) -> bool:
    return any(is_topic_repeat(candidate, item) for item in existing)


async def generate_topic_with_llm(
    llm: LLM,
    *,
    mode: str,
    preset: str | None = None,
    theme: str | None = None,
    suggestion: str | None = None,
    used_topics: Sequence[str] = (),
    cancel_event: asyncio.Event | None = None,
    rng: random.Random | None = None,
) -> str:
    cleaned_theme = (theme or "").strip()
    cleaned_suggestion = clean_generated_topic(suggestion or "")
    if (
        cleaned_suggestion
        and not cleaned_theme
        and not _matches_any(cleaned_suggestion, used_topics)
    ):
        return cleaned_suggestion

    pool_key = resolve_pool_key(mode, preset)
    local_rng = rng or random.Random()
    used_angles: set[str] = set()
    avoid_list = list(used_topics)
    cancel = cancel_event or asyncio.Event()

    for _attempt in range(MAX_REGENERATIONS + 1):
        if cancel.is_set():
            raise TopicGenerationError(GENERATION_FAILED_MESSAGE)
        angle = _pick_angle(pool_key, used_angles, local_rng)
        temperature = round(local_rng.uniform(TOPIC_TEMP_MIN, TOPIC_TEMP_MAX), 2)
        messages = build_topic_messages(
            mode=mode,
            preset=preset,
            angle=angle,
            theme=cleaned_theme or None,
            suggestion=cleaned_suggestion or None,
            used_topics=avoid_list,
        )
        parts: list[str] = []
        async for delta in llm.chat_stream(
            messages,
            thinking=False,
            max_thinking_tokens=0,
            max_tokens=TOPIC_MAX_TOKENS,
            temperature=temperature,
            cancel_event=cancel,
        ):
            if delta.kind == "answer":
                parts.append(delta.text)
        candidate = clean_generated_topic("".join(parts))
        if candidate and not _matches_any(candidate, avoid_list):
            return candidate
        if candidate:
            avoid_list.insert(0, candidate)

    raise TopicGenerationError(GENERATION_FAILED_MESSAGE)
