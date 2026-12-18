import argparse
import asyncio
import contextlib
import json
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bench.p1_transport import (
    FRAME_BYTES,
    FRAME_MS,
    FRAME_SAMPLES,
    HarnessConfig,
    HarnessResult,
    InProcessWsTransport,
    LiveWsTransport,
    WsTransport,
    load_wav_16k_pcm,
    slice_20ms_frames,
)
from voice_agent.app_main import ModelBundle, create_server_app
from voice_agent.config.modes import DEFAULT_MODES_PATH
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.middleware import SESSION_COOKIE_NAME
from voice_agent.models.fakes import (
    FakeFinalSTT,
    FakeLLM,
    FakeStreamingSTT,
    FakeTTS,
    FakeVAD,
)
from voice_agent.ops.stamp import RESULTS_DIR
from voice_agent.protocol.codec import (
    MSG_AUDIO_DOWN,
    MSG_AUDIO_UP,
    AudioFrame,
    decode_frame,
    encode_frame,
)
from voice_agent.session.playback import WatchdogConfig

DEFAULT_WAV = Path(__file__).resolve().parent / "fixtures" / "own-speech-65s.wav"
DEFAULT_URL = "ws://127.0.0.1:8765/ws"


class _HarnessRunner:
    def __init__(self, transport: WsTransport, config: HarnessConfig) -> None:
        self._ws = transport
        self._cfg = config
        self._ctrl_seq = 0
        self._audio_seq = 0
        self._result = HarnessResult(session_id="")
        self._turn_first_audio: dict[int, float] = {}
        self._turn_audio_ms: dict[int, int] = {}
        self._turn_last_seq: dict[int, int] = {}
        self._turn_stopped: set[int] = set()
        self._ack_tasks: list[asyncio.Task[None]] = []
        self._first_audio_ev = asyncio.Event()
        self._barge_in_pending = False
        self._barge_in_done = asyncio.Event()
        self._state_events: list[str] = []
        self._state_changed = asyncio.Event()
        self._turn_idle_ev = asyncio.Event()
        self._saw_speaking_or_error = False
        self._last_speech_sent_s: float | None = None

    def _next_ctrl_seq(self) -> int:
        self._ctrl_seq += 1
        return self._ctrl_seq

    async def _send_json(self, payload: dict[str, Any]) -> None:
        await self._ws.send_text(json.dumps(payload))

    async def _send_audio_frames(self, frames: Sequence[bytes]) -> None:
        delay_s = (FRAME_MS / 1000.0) * self._cfg.pace if self._cfg.pace > 0 else 0.0
        for pcm in frames:
            self._audio_seq += 1
            frame = AudioFrame(
                msg_type=MSG_AUDIO_UP,
                flags=0,
                seq=self._audio_seq,
                turn_id=0,
                ts_ms=(self._audio_seq - 1) * FRAME_MS,
                pcm=pcm,
            )
            await self._ws.send_bytes(encode_frame(frame))
            if any(pcm):
                self._last_speech_sent_s = time.monotonic()
            if delay_s > 0:
                await asyncio.sleep(delay_s)

    async def _schedule_eot_ack(self, turn_id: int, total_ms: int, eot_seq: int) -> None:
        if self._barge_in_pending:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._barge_in_done.wait(), timeout=2.0)
            if turn_id in self._turn_stopped:
                return
        if self._cfg.pace > 0:
            started = self._turn_first_audio.get(turn_id, time.monotonic())
            elapsed_ms = (time.monotonic() - started) * 1000.0
            remaining_s = max(0.0, (total_ms - elapsed_ms) / 1000.0) * self._cfg.pace
            if remaining_s > 0:
                await asyncio.sleep(remaining_s)
        if turn_id in self._turn_stopped:
            return
        self._result.turns_acked += 1
        await self._send_json(
            {
                "type": "tts.playback_ack",
                "ctrl_seq": self._next_ctrl_seq(),
                "turn_id": turn_id,
                "played_ms": total_ms,
                "last_chunk_idx": eot_seq,
            }
        )

    async def _handle_audio_frame(self, payload: bytes) -> None:
        frame = decode_frame(payload)
        if frame.msg_type != MSG_AUDIO_DOWN:
            return
        self._result.audio_down_frames += 1
        tid = frame.turn_id
        if frame.end_of_turn:
            total_ms = self._turn_audio_ms.get(tid, frame.ts_ms)
            self._ack_tasks.append(
                asyncio.create_task(self._schedule_eot_ack(tid, total_ms, frame.seq))
            )
            return
        if tid not in self._turn_first_audio:
            now = time.monotonic()
            self._turn_first_audio[tid] = now
            self._first_audio_ev.set()
            self._saw_speaking_or_error = True
            delta_ms = (
                None
                if self._last_speech_sent_s is None
                else round((now - self._last_speech_sent_s) * 1000.0, 3)
            )
            self._result.turn_latencies.append({"turn_id": tid, "client_first_audio_ms": delta_ms})
        dur_ms = (len(frame.pcm) * 1000) // (frame.sample_rate * 2)
        self._turn_audio_ms[tid] = self._turn_audio_ms.get(tid, 0) + dur_ms
        self._turn_last_seq[tid] = frame.seq
        self._result.audio_down_ms += dur_ms

    async def _handle_event(self, ev: dict[str, Any]) -> None:
        self._result.events.append(ev)
        ev_type = ev.get("type")
        if ev_type == "tts.stop":
            self._result.tts_stops += 1
            tid = int(ev["turn_id"])
            self._turn_stopped.add(tid)
            started = self._turn_first_audio.get(tid, time.monotonic())
            total_ms = self._turn_audio_ms.get(tid, 0)
            elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
            played_ms = (
                min(total_ms, max(20, total_ms // 2))
                if self._cfg.pace == 0.0 and total_ms > 0
                else min(total_ms, elapsed_ms)
            )
            self._result.turns_acked += 1
            await self._send_json(
                {
                    "type": "tts.playback_ack",
                    "ctrl_seq": self._next_ctrl_seq(),
                    "turn_id": tid,
                    "played_ms": played_ms,
                    "last_chunk_idx": self._turn_last_seq.get(tid),
                }
            )
            return
        if ev_type == "error" and ev.get("code") == "llm_timeout":
            self._saw_speaking_or_error = True
            return
        if ev_type == "session.state":
            state = str(ev.get("state", ""))
            self._state_events.append(state)
            self._state_changed.set()
            if state == "active_speaking":
                self._saw_speaking_or_error = True
            if state == "active_listening" and self._saw_speaking_or_error:
                self._turn_idle_ev.set()

    async def _receiver_loop(self) -> None:
        while True:
            kind, payload = await self._ws.receive()
            if kind == "close":
                return
            if kind == "bytes":
                await self._handle_audio_frame(payload)
            else:
                await self._handle_event(json.loads(payload))

    async def _wait_for_state(self, expected: str, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not self._state_events or self._state_events[-1] != expected:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"timed out waiting for state {expected!r}")
            self._state_changed.clear()
            await asyncio.wait_for(self._state_changed.wait(), timeout=rem)

    async def run(self, pcm_16k: bytes) -> HarnessResult:
        hello: dict[str, Any] = {
            "type": "session.hello",
            "mode": "new",
            "session_mode": self._cfg.mode,
            "headphones": self._cfg.headphones,
            "client_id": "p1-harness",
            "last_acked_server_seq": 0,
        }
        if self._cfg.topic:
            hello["topic"] = self._cfg.topic
        await self._send_json(hello)
        kind, raw_welcome = await self._ws.receive()
        if kind != "text":
            raise RuntimeError(f"expected welcome JSON, got {kind}")
        welcome = json.loads(raw_welcome)
        if welcome.get("type") != "session.welcome":
            raise RuntimeError(f"unexpected handshake response: {welcome}")
        self._result.session_id = str(welcome["session_id"])
        self._result.events.append(welcome)

        recv_task = asyncio.create_task(self._receiver_loop())
        try:
            await self._wait_for_state("active_listening")
            if self._cfg.mode == "system_design":
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._turn_idle_ev.wait(), timeout=self._cfg.turn_wait_timeout_s
                    )
                self._turn_idle_ev.clear()
                self._saw_speaking_or_error = False
                self._first_audio_ev.clear()
            if self._cfg.inject_pause_resume:
                await self._send_json({"type": "session.pause", "ctrl_seq": self._next_ctrl_seq()})
                await self._wait_for_state("paused")
                await self._send_json({"type": "session.resume", "ctrl_seq": self._next_ctrl_seq()})
                await self._wait_for_state("active_listening")

            self._barge_in_pending = self._cfg.inject_barge_in
            frames = slice_20ms_frames(pcm_16k, trailing_silence_ms=self._cfg.trailing_silence_ms)
            await self._send_audio_frames(frames)

            if self._cfg.inject_barge_in:
                await asyncio.wait_for(
                    self._first_audio_ev.wait(), timeout=self._cfg.turn_wait_timeout_s
                )
                barge_pcm = pcm_16k[: FRAME_BYTES * 8] or (b"\x10\x00" * (FRAME_SAMPLES * 8))
                barge_frames = slice_20ms_frames(
                    barge_pcm, trailing_silence_ms=self._cfg.trailing_silence_ms
                )
                self._turn_idle_ev.clear()
                self._saw_speaking_or_error = False
                await self._send_audio_frames(barge_frames)
                self._barge_in_pending = False
                self._barge_in_done.set()

            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._turn_idle_ev.wait(), timeout=self._cfg.turn_wait_timeout_s
                )
            if self._ack_tasks:
                await asyncio.gather(*self._ack_tasks, return_exceptions=True)

            await self._send_json({"type": "session.end", "ctrl_seq": self._next_ctrl_seq()})
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(recv_task, timeout=5.0)
        finally:
            if not recv_task.done():
                recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await recv_task
            await self._ws.close()

        if self._cfg.output_jsonl is not None:
            self._cfg.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self._cfg.output_jsonl.open("w", encoding="utf-8") as fh:
                for row in self._result.turn_latencies:
                    fh.write(json.dumps(row) + "\n")
        return self._result


HARNESS_TOKEN = "p1-harness-token"


async def run_live_ws(url: str, pcm_16k: bytes, config: HarnessConfig) -> HarnessResult:
    import httpx
    from websockets.asyncio.client import connect
    from websockets.typing import Origin

    parsed = urlparse(url)
    host = parsed.netloc or "127.0.0.1:8765"
    origin = Origin(f"http://{host}")
    async with httpx.AsyncClient(base_url=f"http://{host}") as http:
        index = await http.get("/")
        cookie = "; ".join(f"{name}={value}" for name, value in index.cookies.items())
    async with connect(url, origin=origin, additional_headers={"Cookie": cookie}) as ws:
        return await _HarnessRunner(LiveWsTransport(ws), config).run(pcm_16k)


async def run_in_process_fakes(
    pcm_16k: bytes,
    config: HarnessConfig,
    *,
    latency_log_path: Path | None = None,
    stall_llm_s: float = 0.0,
    watchdogs: WatchdogConfig | None = None,
    vad_probs: Sequence[float] | None = None,
    responses: Sequence[str] = (
        "Today we are designing a URL shortener. How would you begin?",
        "Good point. Tell me about scaling and replication.",
        "Sure, let's adjust the design.",
    ),
) -> HarnessResult:
    worker = GpuWorker()
    speech_windows = max(5, len(pcm_16k) // 1024)
    default_probs = (
        list(vad_probs) if vad_probs is not None else ([0.9] * speech_windows + [0.1] * 20)
    )

    async def factory() -> ModelBundle:
        return ModelBundle(
            worker=worker,
            vad=FakeVAD(default_probs),
            streaming_stt=FakeStreamingSTT(worker, words=("we", "use", "kafka")),
            final_stt=FakeFinalSTT(worker, transcripts=("We use Kafka.", "Hold on.")),
            llm=FakeLLM(worker, responses=responses, first_token_delay_s=stall_llm_s),
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=3),
        )

    with tempfile.TemporaryDirectory() as tmp_data:
        app = create_server_app(
            models_factory=factory,
            latency_log_path=latency_log_path or (RESULTS_DIR / "harness-fake-turns.jsonl"),
            low_power_checker=lambda: False,
            watchdogs=watchdogs,
            data_dir=Path(tmp_data),
            session_token=HARNESS_TOKEN,
        )
        async with app.router.lifespan_context(app):
            transport = InProcessWsTransport(app, cookie=f"{SESSION_COOKIE_NAME}={HARNESS_TOKEN}")
            await transport.start()
            return await _HarnessRunner(transport, config).run(pcm_16k)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Headless P1 WebSocket voice harness")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--wav", type=Path, default=DEFAULT_WAV)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--mode", default="system_design")
    p.add_argument("--topic", default=None)
    p.add_argument("--headphones", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--pace", type=float, default=1.0)
    p.add_argument("--barge-in", action="store_true")
    p.add_argument("--pause-resume", action="store_true")
    p.add_argument("--stall-llm-s", type=float, default=0.0)
    p.add_argument("--in-process-fakes", action="store_true")
    p.add_argument("--output-jsonl", type=Path, default=None)
    p.add_argument("--modes", type=Path, default=DEFAULT_MODES_PATH)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    pcm = load_wav_16k_pcm(args.wav, max_seconds=args.max_seconds)
    out = args.output_jsonl or (
        RESULTS_DIR / f"p1-harness-{time.strftime('%Y%m%dT%H%M%S%z')}.jsonl"
    )
    cfg = HarnessConfig(
        mode=args.mode,
        headphones=args.headphones,
        topic=args.topic,
        pace=0.0 if args.fast else args.pace,
        inject_barge_in=args.barge_in,
        inject_pause_resume=args.pause_resume,
        expect_llm_stall=args.stall_llm_s > 0,
        output_jsonl=out,
    )
    coro = (
        run_in_process_fakes(pcm, cfg, stall_llm_s=args.stall_llm_s)
        if args.in_process_fakes
        else run_live_ws(args.url, pcm, cfg)
    )
    res = asyncio.run(coro)
    print(
        json.dumps(
            {
                "session_id": res.session_id,
                "events": len(res.events),
                "audio_down_frames": res.audio_down_frames,
                "audio_down_ms": res.audio_down_ms,
                "turns_acked": res.turns_acked,
                "tts_stops": res.tts_stops,
                "turn_latencies": res.turn_latencies,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
