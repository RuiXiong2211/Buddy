import argparse
import subprocess
import threading
from typing import Any

import psutil

from bench.llm_common import (
    FORMATS,
    GB,
    MODELS,
    build_prefix,
    free_model_memory,
    load_llm,
    load_stack,
    make_sampler,
    new_cache,
    prefill,
    run_turn,
    snapshot,
    user_suffix,
    vm_delta,
)
from voice_agent.ops.stamp import write_result

DESIGN_GB = {"combined_worst_case": 41.1, "combined_with_whisper": 43.1, "gpu_worst_case": 28.0}


def sysctl(name: str) -> str:
    return subprocess.run(
        ["sysctl", "-n", name], capture_output=True, text=True, check=False
    ).stdout.strip()


def top_consumers(limit: int = 12) -> list[dict[str, Any]]:
    rows = []
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        info = proc.info
        if info["memory_info"]:
            rows.append({"name": info["name"], "rss_gb": info["memory_info"].rss / GB})
    merged: dict[str, float] = {}
    for row in rows:
        merged[row["name"]] = merged.get(row["name"], 0.0) + row["rss_gb"]
    ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return [{"name": name, "rss_gb": gb} for name, gb in ranked]


class SystemSampler:
    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self.max_used = 0
        self.max_wired = 0
        self.max_rss = 0
        self.min_available = 1 << 62
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        proc = psutil.Process()
        while not self._stop.is_set():
            mem = psutil.virtual_memory()
            self.max_used = max(self.max_used, mem.total - mem.available)
            self.max_wired = max(self.max_wired, getattr(mem, "wired", 0))
            self.min_available = min(self.min_available, mem.available)
            self.max_rss = max(self.max_rss, proc.memory_info().rss)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "SystemSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def report(self) -> dict[str, float]:
        return {
            "system_used_peak_gb": self.max_used / GB,
            "system_wired_peak_gb": self.max_wired / GB,
            "system_available_min_gb": self.min_available / GB,
            "process_rss_peak_gb": self.max_rss / GB,
        }


def used_gb() -> float:
    mem = psutil.virtual_memory()
    return (mem.total - mem.available) / GB


def main() -> int:
    import mlx.core as mx

    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    args = parser.parse_args()
    fmt = FORMATS[args.model]
    info = mx.device_info()
    payload: dict[str, Any] = {
        "model": MODELS[args.model],
        "iogpu_wired_limit_mb": sysctl("iogpu.wired_limit_mb"),
        "hw_memsize_gb": int(sysctl("hw.memsize")) / GB,
        "metal_device_info": {
            k: v for k, v in info.items() if isinstance(v, int | float | str | bool)
        },
        "max_recommended_working_set_gb": int(info["max_recommended_working_set_size"]) / GB,
        "top_consumers_baseline": top_consumers(),
        "design_gb": DESIGN_GB,
    }
    payload["system_used_baseline_gb"] = used_gb()
    before = snapshot()
    mx.reset_peak_memory()
    with SystemSampler() as sampler:
        stack = load_stack()
        model, tokenizer, _ = load_llm(args.model)
        free_model_memory()
        loaded = snapshot()
        payload["system_used_after_load_gb"] = used_gb()
        with SystemSampler() as steady:
            for mode in ("off", "low"):
                cache = new_cache(model)
                prefill(model, cache, build_prefix(tokenizer, fmt, mode), 512)
                run_turn(
                    model, tokenizer, fmt, cache, user_suffix(tokenizer, fmt, mode), mode,
                    max_content=200, sampler=make_sampler(),
                )  # fmt: skip
                del cache
                free_model_memory()
        after = snapshot()
    del stack
    payload["sampler_load_and_run"] = sampler.report()
    payload["sampler_run_only"] = steady.report()
    payload["mx_peak_total_gb"] = after["mx_peak_gb"]
    payload["mx_active_loaded_gb"] = loaded["mx_active_gb"]
    payload["postgres_rss_gb"] = after["postgres_rss_gb"]
    payload["vm_delta"] = vm_delta(before, after)
    payload["swap_used_mb"] = {"before": before["swap_used_mb"], "after": after["swap_used_mb"]}
    payload["top_consumers_at_end"] = top_consumers()
    payload["system_used_delta_peak_gb"] = (
        payload["sampler_run_only"]["system_used_peak_gb"] - payload["system_used_baseline_gb"]
    )
    print(f"wrote {write_result(f'llm-memory-{args.model}', payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
