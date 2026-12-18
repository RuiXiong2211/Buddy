import json
import re
from collections.abc import Mapping, Sequence

_TURN_LINE_RE = re.compile(r"^\[turn\s+(\d+),\s+[^\]]+\]\s+Candidate:\s+(.+)$")


def _first_candidate_quote(messages: Sequence[Mapping[str, str]]) -> tuple[int, str]:
    for msg in messages:
        if msg.get("role") != "user":
            continue
        for line in msg.get("content", "").splitlines():
            match = _TURN_LINE_RE.match(line.strip())
            if match:
                turn = int(match.group(1))
                words = match.group(2).strip().split()[:12]
                if words:
                    return turn, " ".join(words)
    return 1, "stateless API servers"


def scripted_fake_scoring_reply(messages: Sequence[Mapping[str, str]]) -> str | None:
    if not messages or messages[0].get("role") != "system":
        return None
    sys_text = messages[0].get("content", "")
    if "strict but fair Staff Engineer scoring a mock system design interview" in sys_text:
        turn, quote = _first_candidate_quote(messages)
        payload = {
            "axes": [
                {
                    "id": "requirements",
                    "covered": True,
                    "score": 4,
                    "summary": "Clear functional scope and baseline constraints were stated.",
                    "evidence": [{"turn": turn, "quote": quote}],
                    "gap": "Quantify p99 latency and durability SLOs explicitly.",
                },
                {
                    "id": "capacity",
                    "covered": False,
                    "score": None,
                    "summary": "No back-of-the-envelope QPS or storage estimate was given.",
                    "evidence": [],
                    "gap": (
                        "Estimate peak QPS, bandwidth, and annual storage before picking stores."
                    ),
                },
                {
                    "id": "api_data",
                    "covered": True,
                    "score": 4,
                    "summary": "Core API endpoints and storage split were outlined cleanly.",
                    "evidence": [{"turn": turn, "quote": quote}],
                    "gap": "Define idempotency keys and pagination contracts.",
                },
                {
                    "id": "scaling",
                    "covered": True,
                    "score": 3,
                    "summary": "Stateless API tier and Redis caching were proposed.",
                    "evidence": [{"turn": turn, "quote": quote}],
                    "gap": "Explain sharding keys and failover when the primary saturates.",
                },
                {
                    "id": "tradeoffs",
                    "covered": True,
                    "score": 3,
                    "summary": "Cache-aside latency benefits were touched on briefly.",
                    "evidence": [{"turn": turn, "quote": quote}],
                    "gap": "Compare cache invalidation strategies and consistency trade-offs.",
                },
                {
                    "id": "communication",
                    "covered": True,
                    "score": 4,
                    "summary": "Structured progression through components with clear phrasing.",
                    "evidence": [{"turn": turn, "quote": quote}],
                    "gap": "State assumptions aloud before moving between stages.",
                },
            ],
            "overall": {
                "bar": "meets",
                "summary": (
                    "Solid high-level architecture with clear communication; "
                    "add explicit capacity math and deeper failure-mode trade-offs."
                ),
            },
            "drills": [
                {
                    "axis": "capacity",
                    "title": "Back-of-the-envelope QPS and storage",
                    "task": "Estimate DAU, peak QPS, read/write ratio, and 5-year storage aloud.",
                    "minutes": 10,
                    "success": "Every assumption is stated aloud and peak QPS is derived cleanly.",
                },
                {
                    "axis": "scaling",
                    "title": "Partitioning and hot-key mitigation",
                    "task": "Design the shard key and mitigation plan for a 10x hot partition.",
                    "minutes": 15,
                    "success": (
                        "You name the shard key, rebalancing strategy, and hot-key fallback."
                    ),
                },
                {
                    "axis": "tradeoffs",
                    "title": "Cache invalidation failure matrix",
                    "task": (
                        "Compare write-through, write-back, and cache-aside under Redis failure."
                    ),
                    "minutes": 10,
                    "success": (
                        "You state consistency window and tail-latency impact for each option."
                    ),
                },
            ],
        }
        return json.dumps(payload, ensure_ascii=False)
    if "written Commend, Recommend, Commend (CRC) evaluation" in sys_text:
        _, quote = _first_candidate_quote(messages)
        payload = {
            "commend_1": (
                f'You opened with clear phrasing such as "{quote}" '
                "and kept a steady narrative arc throughout the talk."
            ),
            "recommend": (
                "Trim verbal fillers and tighten transitions between your opening "
                "claim and supporting evidence so the pacing stays crisp."
            ),
            "commend_2": (
                "Your closing landed cleanly and left the audience with a memorable takeaway."
            ),
            "summary": (
                "A clear, well-structured speech with strong delivery fundamentals "
                "and room to sharpen pacing."
            ),
            "focus_next": (
                "Practice a 2-minute run pausing silently for one second "
                "instead of using filler words."
            ),
        }
        return json.dumps(payload, ensure_ascii=False)
    return None
