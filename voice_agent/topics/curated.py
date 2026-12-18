import random
from collections.abc import Iterable

from voice_agent.topics.repeat import is_topic_repeat

VALID_PRESETS = frozenset(("tm_standard", "tm_topics"))

SYSTEM_DESIGN_TOPICS: tuple[str, ...] = (
    "Design a URL shortener",
    "Design a distributed rate limiter",
    "Design a global payment ledger",
    "Design a multi-region notification service",
    "Design a real-time collaborative document editor",
    "Design a live ride-hailing dispatch engine",
    "Design an event-driven webhook delivery platform",
    "Design a scalable chat and presence service",
    "Design a distributed job scheduler",
    "Design a video transcoding and streaming pipeline",
    "Design a global content delivery network",
    "Design a high-throughput metrics ingestion pipeline",
    "Design a distributed key-value cache",
    "Design a full-text search engine for e-commerce",
    "Design a fraud detection scoring pipeline",
    "Design a feature flag evaluation service",
    "Design a cloud object storage service",
    "Design a ride-sharing ETA prediction system",
    "Design a ticketing system for high-demand concerts",
    "Design a distributed lock manager",
    "Design a social news feed ranking pipeline",
    "Design an online multiplayer matchmaking service",
    "Design a log aggregation and querying platform",
    "Design a proximity search service for nearby places",
    "Design an ad click attribution pipeline",
    "Design a hotel booking and inventory system",
    "Design a file synchronization client and backend",
    "Design a continuous integration build farm",
    "Design a distributed tracing collector",
    "Design a stock exchange order matching engine",
    "Design a web crawler with politeness controls",
    "Design a real-time leaderboard for mobile games",
    "Design a multi-tenant API gateway",
    "Design a package registry and artifact mirror",
    "Design a food delivery order tracking system",
    "Design a calendar scheduling and conflict service",
    "Design a secrets management vault",
    "Design an email spam filtering pipeline",
    "Design a live auction bidding platform",
    "Design a healthcare appointment reminder service",
    "Design a geofenced fleet telemetry backend",
    "Design a digital wallet with instant transfers",
    "Design a comment moderation workflow engine",
    "Design a podcast hosting and analytics service",
    "Design a serverless function execution platform",
)

TM_STANDARD_TOPICS: tuple[str, ...] = (
    "The quiet power of saying no",
    "What a missed train taught me about patience",
    "Why small daily habits outlast big resolutions",
    "Lessons from my worst public speaking moment",
    "How cooking for friends builds real community",
    "The hidden cost of multitasking at work",
    "Finding calm inside a noisy city",
    "Why curiosity beats certainty in leadership",
    "A letter to my twenty-year-old self",
    "The art of listening without fixing",
    "What endurance running taught me about setbacks",
    "Why boredom is essential for fresh ideas",
    "How a borrowed book changed my career",
    "The courage to ask a simple question",
    "Turning feedback into fuel instead of fear",
    "Why we remember stories better than statistics",
    "Reclaiming your mornings from endless notifications",
    "What volunteering revealed about everyday kindness",
    "The beauty of finishing something imperfect",
    "How mentoring a beginner sharpened my own craft",
    "Why awkward silences are worth keeping",
    "Navigating a sudden detour in life plans",
    "The underrated skill of explaining complex things simply",
    "What travel taught me about home",
    "Building trust one kept promise at a time",
    "Why slowing down helps teams move faster",
    "A childhood hobby I rediscovered as an adult",
    "How humor defuses tension in hard rooms",
    "The difference between being busy and being useful",
    "What gardening taught me about long-term effort",
    "Saying thank you before it feels overdue",
    "How to recover gracefully after a mistake",
    "Why good boundaries protect your best work",
    "The unexpected gift of an honest disagreement",
    "Designing a life around energy rather than hours",
    "What music brings out when words fall short",
    "Learning a new skill from scratch after thirty",
    "Why showing up consistently beats waiting for inspiration",
    "The stories our family recipes carry forward",
    "How a five-minute walk resets a difficult afternoon",
    "Choosing depth in an age of quick summaries",
    "What team sports taught me about accountability",
    "The relief of letting go of outdated goals",
    "How clear writing leads to clearer thinking",
    "Why every great project starts with a messy draft",
)

TM_TOPICS_PROMPTS: tuple[str, ...] = (
    "What is one everyday object you could not live without?",
    "If you had an extra hour every morning, how would you spend it?",
    "Describe a meal that immediately reminds you of home",
    "What skill would you love to master overnight?",
    "Tell us about a small kindness from a stranger you still remember",
    "If you could revisit one afternoon from your past, which would it be?",
    "What advice would you give someone starting their very first job?",
    "Which season of the year best matches your personality?",
    "What is a book or film you always recommend to friends?",
    "Describe a place where you immediately feel relaxed",
    "What is the best mistake you have ever learned from?",
    "If you could host dinner for three guests, who would you invite?",
    "What tradition do you hope never disappears?",
    "Tell us about a time you changed your mind about something important",
    "What sound instantly puts you in a good mood?",
    "If you had to teach a thirty-minute class tomorrow, what would you teach?",
    "What is one habit you are proud of building?",
    "Describe a journey that did not go according to plan",
    "What makes a great neighbor in a busy neighborhood?",
    "If you could spend a month in any city, where would you go?",
    "What is a simple pleasure that costs nothing?",
    "Tell us about a teacher or coach who shaped how you think",
    "What invention from the last twenty years surprised you most?",
    "If you found an unexpected free weekend, what would you do?",
    "What is one rule you think everyone should follow in meetings?",
    "Describe an item you kept far longer than anyone expected",
    "What gives you optimism about the next ten years?",
    "Tell us about a conversation that stayed with you for years",
    "If you could instantly speak another language, which would you pick?",
    "What is the most memorable gift you have ever given or received?",
    "How do you recharge after an exhausting week?",
    "What childhood game should adults still play today?",
    "Describe a moment when preparation really paid off",
    "What local spot deserves far more visitors?",
    "If your life had a theme song right now, what would it be?",
    "What is something you used to fear that now feels easy?",
    "Tell us about a team you loved being part of",
    "What question do you wish people asked you more often?",
    "If you could redesign one daily chore, which would you fix?",
    "What makes a good friend easy to talk to?",
    "Describe a sunrise, sunset, or view you will never forget",
    "What is one piece of technology you would happily give up?",
    "Tell us about a risk that turned out better than expected",
    "What lesson from nature applies to everyday life?",
    "If you wrote a short guidebook to your hometown, what would be chapter one?",
)

CURATED_POOLS: dict[str, tuple[str, ...]] = {
    "system_design": SYSTEM_DESIGN_TOPICS,
    "tm_standard": TM_STANDARD_TOPICS,
    "tm_topics": TM_TOPICS_PROMPTS,
}


def resolve_pool_key(mode: str, preset: str | None = None) -> str:
    if mode == "toastmasters":
        if preset in VALID_PRESETS:
            return preset
        return "tm_standard"
    return "system_design"


def suggest_curated_topics(
    mode: str,
    *,
    preset: str | None = None,
    used_topics: Iterable[str] = (),
    count: int = 6,
    rng: random.Random | None = None,
) -> list[str]:
    if count <= 0:
        return []
    used = tuple(used_topics)
    pool = CURATED_POOLS[resolve_pool_key(mode, preset)]
    available = [
        topic for topic in pool if not any(is_topic_repeat(topic, existing) for existing in used)
    ]
    shuffler = rng or random.Random()
    shuffler.shuffle(available)
    return available[:count]
