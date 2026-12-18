from typing import Any

from bench.llm_common import (
    GPT_OSS,
    MODELS,
    encode,
    free_model_memory,
    load_llm,
    make_sampler,
    new_cache,
    prefill,
    run_turn,
)
from voice_agent.ops.stamp import write_result

SYSTEM = (
    "You are a Staff Systems Engineer conducting a live voice system design interview. "
    "Respond in 1 to 3 concise spoken sentences (no markdown, no bullet lists). Acknowledge the "
    "candidate's point briefly, then ask one focused follow-up probing requirements, capacity "
    "estimates, data model, scaling bottlenecks, or tradeoffs."
)
TURNS = [
    "I would start with a load balancer and a few stateless app servers behind it.",
    "For the database I would use Postgres with read replicas for the heavy read traffic.",
    "We expect about ten thousand writes per second at peak, mostly small rows.",
    "I would shard by user id so each user's data lives on one node.",
    "To handle failures, I would add a queue between the API and the writers.",
    "I think eventual consistency is fine for the feed, but not for payments.",
]
VARIANTS = {
    "final_only": ("off", "<|channel|>final<|message|>"),
    "empty_analysis": (
        "off",
        "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>",
    ),
    "low_native": ("low", ""),
}
LEAK_MARKERS = ("We need to", "The user", "<|", "analysis", "…………")


def run_variant(model, tok, name: str, mode: str, forced: str) -> list[dict[str, Any]]:
    rows = []
    for turn in TURNS:
        cache = new_cache(model)
        prefix = encode(tok, GPT_OSS.system(SYSTEM, "low"))
        suffix = encode(tok, GPT_OSS.user(turn) + "<|start|>assistant" + forced)
        prefill(model, cache, prefix, 512)
        result = run_turn(
            model, tok, GPT_OSS, cache, suffix, mode,
            max_content=70, sampler=make_sampler(), cap=64,
        )  # fmt: skip
        text = tok.decode([t for t, c in zip(result.tokens, result.is_content, strict=True) if c])
        rows.append(
            {
                "variant": name,
                "turn": turn,
                "think_tokens": result.think_tokens,
                "first_content_ms": (result.first_content_s() or 0) * 1000,
                "text": text,
                "leak": any(m in text for m in LEAK_MARKERS),
            }
        )
        del cache
    return rows


def main() -> int:
    model, tok, _ = load_llm("gpt-oss")
    free_model_memory()
    payload: dict[str, Any] = {"model": MODELS["gpt-oss"], "system": SYSTEM, "rows": []}
    for name, (mode, forced) in VARIANTS.items():
        run_variant(model, tok, name, mode, forced)
        rows = run_variant(model, tok, name, mode, forced)
        payload["rows"].extend(rows)
        leaks = sum(r["leak"] for r in rows)
        print(f"{name}: leaks {leaks}/{len(rows)}", flush=True)
        for r in rows:
            print("   ", r["think_tokens"], round(r["first_content_ms"]), repr(r["text"][:110]))
    print(f"wrote {write_result('spike-gptoss-off', payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
