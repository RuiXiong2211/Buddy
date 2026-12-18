import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROTECTED_PORT = 8766
MAX_CONSECUTIVE_FAILURES = 5


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Opt-in soak test: back-to-back sessions over the ws")
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--fake-models", action="store_true")
    p.add_argument("--port", type=int, default=8801)
    p.add_argument("--url", default=None, help="drive an already running server instead")
    p.add_argument("--stats-file", type=Path, default=None, help="stats JSONL of that server")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--wav", type=Path, default=REPO / "bench" / "fixtures" / "own-speech-65s.wav")
    p.add_argument("--utterance-s", type=float, default=8.0)
    p.add_argument("--pace", type=float, default=1.0)
    p.add_argument("--sample-interval-s", type=float, default=10.0)
    p.add_argument("--window-s", type=float, default=600.0)
    p.add_argument("--max-growth-mb", type=float, default=512.0)
    p.add_argument("--max-p95-ms", type=float, default=2000.0)
    p.add_argument("--allow-error", action="append", default=[])
    return p.parse_args(argv)


def read_samples(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def wait_ready(port: int, proc: subprocess.Popen[bytes], timeout_s: float = 600.0) -> None:
    deadline = time.monotonic() + timeout_s
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/health", headers={"Host": f"127.0.0.1:{port}"}
    )
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(request, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError("server did not become ready")


def spawn_server(args: argparse.Namespace, out: Path) -> subprocess.Popen[bytes]:
    env = dict(os.environ)
    env["VOICE_AGENT_DATA_DIR"] = str(out / "data")
    env["VOICE_AGENT_STATS_JSONL"] = str(out / "stats.jsonl")
    env["VOICE_AGENT_STATS_INTERVAL_S"] = str(args.sample_interval_s)
    cmd = [sys.executable, "-m", "voice_agent", "--port", str(args.port)]
    cmd += ["--latency-log", str(out / "turns.jsonl")]
    if args.fake_models:
        cmd.append("--fake-models")
    log = (out / "server.log").open("wb")
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


async def run_session(url: str, pcm: bytes, config):
    from bench.p1_harness import run_live_ws

    return await run_live_ws(url, pcm, config)


async def drive(args: argparse.Namespace, url: str, proc: subprocess.Popen[bytes] | None):
    sys.path.insert(0, str(REPO))
    from bench.p1_transport import HarnessConfig, load_wav_16k_pcm

    pcm = load_wav_16k_pcm(args.wav, max_seconds=args.utterance_s)
    config = HarnessConfig(pace=args.pace, turn_wait_timeout_s=30.0)
    deadline = time.monotonic() + args.minutes * 60.0
    latencies: list[float] = []
    errors: list[str] = []
    sessions = 0
    failures = 0
    while time.monotonic() < deadline and failures < MAX_CONSECUTIVE_FAILURES:
        if proc is not None and proc.poll() is not None:
            errors.append(f"server_exit_{proc.returncode}")
            break
        try:
            result = await run_session(url, pcm, config)
        except Exception as exc:
            errors.append(f"client_exception:{type(exc).__name__}")
            failures += 1
            await asyncio.sleep(1.0)
            continue
        failures = 0
        sessions += 1
        errors += [str(e.get("code")) for e in result.events if e.get("type") == "error"]
        latencies += [
            float(row["client_first_audio_ms"])
            for row in result.turn_latencies
            if row.get("client_first_audio_ms") is not None
        ]
        if sessions % 25 == 0:
            print(f"{sessions} sessions, {len(latencies)} turn latencies", flush=True)
    return sessions, latencies, errors


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.url is None and args.port == PROTECTED_PORT:
        print(f"refusing to spawn a server on {PROTECTED_PORT}", file=sys.stderr)
        return 2
    out = args.out or REPO / "bench" / "results" / f"soak-{time.strftime('%Y%m%dT%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    from voice_agent.ops.soak_analysis import DEFAULT_EXPECTED_ERROR_CODES, evaluate

    proc = None if args.url else spawn_server(args, out)
    url = args.url or f"ws://127.0.0.1:{args.port}/ws"
    stats_path = args.stats_file or (out / "stats.jsonl")
    try:
        if proc is not None:
            wait_ready(args.port, proc)
        sessions, latencies, errors = asyncio.run(drive(args, url, proc))
    finally:
        if proc is not None:
            stop_server(proc)
    samples = read_samples(stats_path)
    window_s = min(args.window_s, args.minutes * 60.0 / 3.0)
    try:
        failures = evaluate(
            samples=samples,
            latencies_ms=latencies,
            error_codes=errors,
            window_s=window_s,
            max_growth_mb=args.max_growth_mb,
            max_p95_ms=args.max_p95_ms,
            expected_errors=DEFAULT_EXPECTED_ERROR_CODES | frozenset(args.allow_error),
        )
    except ValueError as exc:
        failures = [str(exc)]
    if not samples:
        failures.append("no stats samples were collected")
    summary = {
        "sessions": sessions,
        "turns": len(latencies),
        "errors": sorted(set(errors)),
        "failures": failures,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
