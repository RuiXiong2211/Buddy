import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient
from websockets.sync.client import connect

from voice_agent.app_main import ModelBundle, create_server_app
from voice_agent.config import load_modes, load_personas
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.app import create_app
from voice_agent.http.ws import WebSocketSessionManager
from voice_agent.http.ws_speech import TRIMMED_SPEECH_NOTE, build_spoken_evaluation_prompt
from voice_agent.metrics.delivery import (
    PRESET_THRESHOLDS,
    PRESET_WINDOWS,
    compute_delivery_metrics,
    resolve_target_thresholds,
)
from voice_agent.models.devfakes import DevFakeLLM
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.models.protocols import WordTiming
from voice_agent.protocol.codec import (
    FLAG_END_OF_TURN,
    MSG_AUDIO_UP,
    AudioFrame,
    decode_frame,
    encode_frame,
)
from voice_agent.session.conversation import Conversation, Utterance
from voice_agent.session.timekeeper import Timekeeper, TimerSignal
from voice_agent.storage import SessionStore

BASE_URL = "http://127.0.0.1:8765"
WS_HEADERS = {
    "Host": "127.0.0.1:8765",
    "Origin": BASE_URL,
    "Cookie": "va_session=tok",
}
REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FailOnceLLM(FakeLLM):
    def __init__(self, worker: GpuWorker, responses: list[str]) -> None:
        super().__init__(worker, responses=responses)
        self.attempts = 0

    async def stream(self, messages, *, max_tokens, cancel_event):
        self.attempts += 1
        if self.attempts == 1:
            raise RuntimeError("transient llm boom")
        async for tok in super().stream(messages, max_tokens=max_tokens, cancel_event=cancel_event):
            yield tok


def _send_audio_frames(ws, count: int, *, seq_start: int = 1) -> int:
    pcm = b"\x00\x01" * 512
    seq = seq_start
    for _ in range(count):
        frame = AudioFrame(
            msg_type=MSG_AUDIO_UP,
            flags=0,
            turn_id=0,
            seq=seq,
            ts_ms=seq * 32,
            pcm=pcm,
        )
        ws.send_bytes(encode_frame(frame))
        seq += 1
    return seq


def _receive_eval_turn(
    ws, *, ack: bool = True, ack_seq: int = 10
) -> tuple[list[dict], list[AudioFrame]]:
    events: list[dict] = []
    frames: list[AudioFrame] = []
    for _ in range(160):
        raw = ws.receive()
        if raw.get("bytes") is not None:
            frame = decode_frame(raw["bytes"])
            frames.append(frame)
            if ack and (frame.flags & FLAG_END_OF_TURN):
                ws.send_json(
                    {
                        "type": "tts.playback_ack",
                        "ctrl_seq": ack_seq,
                        "turn_id": frame.turn_id,
                        "played_ms": frame.ts_ms,
                        "last_chunk_idx": frame.seq,
                        "end_of_turn": True,
                    }
                )
            continue
        ev = json.loads(raw["text"])
        events.append(ev)
        if ev.get("type") == "session.state" and ev.get("state") == "active_listening":
            if any(
                e.get("type") == "transcript.final" and e.get("speaker") == "agent" for e in events
            ):
                break
    return events, frames


@pytest.mark.unit
def test_pause_measurement_between_utterances_and_separate_lead_in_trailing() -> None:
    utterances = [
        Utterance(
            turn_id=0,
            speaker="user",
            status="final",
            text="First part of the speech with ten words right here.",
            at_ms=28_000,
            end_ms=30_000,
        ),
        Utterance(
            turn_id=0,
            speaker="user",
            status="final",
            text="Second part after six seconds of silence in the middle.",
            at_ms=36_000,
            end_ms=40_000,
        ),
    ]
    metrics = compute_delivery_metrics(
        utterances,
        48_000,
        mode_config={"preset": "tm_topics"},
    )
    assert metrics["pauses_measured"] is True
    assert metrics["long_pauses"] == 1
    assert metrics["pause_positions_ms"] == [30_000]
    assert metrics["lead_in_s"] == 28.0
    assert metrics["trailing_s"] == 8.0
    assert metrics["words_per_minute"] == round(20 / (48.0 / 60.0), 1)


@pytest.mark.unit
def test_pause_measurement_within_utterance_reliable_vs_unreliable_word_timings() -> None:
    reliable = (
        WordTiming(w="one", s_ms=1000, e_ms=1300),
        WordTiming(w="two", s_ms=3600, e_ms=4000),
    )
    unreliable_degenerate = (
        WordTiming(w="a", s_ms=6000, e_ms=6000),
        WordTiming(w="b", s_ms=6000, e_ms=6000),
    )
    utterances = [
        Utterance(
            turn_id=0,
            speaker="user",
            status="final",
            text="one two",
            at_ms=1000,
            end_ms=4000,
            word_timings=reliable,
        ),
        Utterance(
            turn_id=0,
            speaker="user",
            status="final",
            text="a b",
            at_ms=5000,
            end_ms=7000,
            word_timings=unreliable_degenerate,
        ),
    ]
    metrics = compute_delivery_metrics(utterances, 8000, mode_config={"preset": "tm_topics"})
    assert metrics["pauses_measured"] is True
    assert metrics["long_pauses"] == 1
    assert metrics["pause_positions_ms"] == [1300]


@pytest.mark.unit
def test_pause_measurement_backward_compatible_with_old_records_without_end_ms() -> None:
    old_transcript = [
        {"speaker": "user", "text": "Older session entry without end_ms.", "at_ms": 1000},
        {"speaker": "user", "text": "Second entry also missing end_ms.", "at_ms": 6000},
    ]
    metrics = compute_delivery_metrics(old_transcript, 10_000, mode_config={"preset": "tm_topics"})
    assert metrics["pauses_measured"] is False
    assert metrics["long_pauses"] is None
    assert metrics["pause_positions_ms"] == []
    assert metrics["lead_in_s"] is None
    assert metrics["trailing_s"] is None


@pytest.mark.unit
def test_conversation_restore_preserves_utterance_timings() -> None:
    async def noop(_ev: dict) -> None:
        return None

    conv = Conversation(system_prompt="sys", emit=noop)
    conv.restore(
        [
            {
                "speaker": "user",
                "text": "Hello world",
                "status": "final",
                "turn_id": 0,
                "at_ms": 1200,
                "end_ms": 2400,
                "word_timings": [
                    {"w": "Hello", "s_ms": 1200, "e_ms": 1600},
                    {"w": "world", "s_ms": 1800, "e_ms": 2400},
                ],
            }
        ]
    )
    assert len(conv.utterances) == 1
    utt = conv.utterances[0]
    assert utt.at_ms == 1200
    assert utt.end_ms == 2400
    assert len(utt.word_timings) == 2


@pytest.mark.unit
def test_preset_windows_and_timekeeper_thresholds_agree() -> None:
    modes = load_modes()
    tm_defaults = modes["toastmasters"].default_mode_config
    assert tm_defaults["target_min_s"] == 300
    assert tm_defaults["target_mid_s"] == 360
    assert tm_defaults["target_max_s"] == 420
    assert PRESET_WINDOWS["tm_standard"] == (300, 420)
    assert PRESET_WINDOWS["tm_topics"] == (60, 120)
    assert resolve_target_thresholds({"preset": "tm_standard"}, tm_defaults) == {
        "green": 300,
        "yellow": 360,
        "red": 420,
        "overtime": 450,
    }
    assert resolve_target_thresholds({"preset": "tm_topics"}, tm_defaults) == {
        "green": 60,
        "yellow": 90,
        "red": 120,
        "overtime": 150,
    }
    assert PRESET_THRESHOLDS["tm_topics"] == resolve_target_thresholds({"preset": "tm_topics"})

    clock = _FakeClock()
    t = PRESET_THRESHOLDS["tm_topics"]
    tk = Timekeeper(
        wrap_up_at_s=None,
        target_s=None,
        thresholds=[
            ("green", t["green"]),
            ("yellow", t["yellow"]),
            ("red", t["red"]),
            ("overtime", t["overtime"]),
        ],
        clock=clock,
    )
    tk.start()
    clock.advance(59)
    assert tk.poll() == []
    clock.advance(1)
    assert tk.poll() == [TimerSignal(signal="green", elapsed_ms=60_000)]
    clock.advance(30)
    assert tk.poll() == [TimerSignal(signal="yellow", elapsed_ms=90_000)]
    clock.advance(30)
    assert tk.poll() == [TimerSignal(signal="red", elapsed_ms=120_000)]
    clock.advance(30)
    assert tk.poll() == [TimerSignal(signal="overtime", elapsed_ms=150_000)]
    assert tk.poll() == []

    tk_resumed = Timekeeper(
        wrap_up_at_s=None,
        target_s=None,
        thresholds=[
            ("green", t["green"]),
            ("yellow", t["yellow"]),
            ("red", t["red"]),
            ("overtime", t["overtime"]),
        ],
        clock=clock,
        initial_elapsed_ms=95_000,
    )
    tk_resumed.start()
    assert tk_resumed.poll() == []
    clock.advance(25)
    assert tk_resumed.poll() == [TimerSignal(signal="red", elapsed_ms=120_000)]


@pytest.mark.unit
def test_finish_speech_while_paused_resumes_and_delivers_evaluation(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=["Clear structure and strong pacing."])
        bundle = ModelBundle(
            worker=worker,
            vad=FakeVAD([0.9] * 6 + [0.05] * 40),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker, transcripts=("Good evening everyone from the podium.",)),
            llm=llm,
            tts=FakeTTS(worker),
        )
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            session_store=store,
            personas=load_personas(),
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                )
                sid = ws.receive_json()["session_id"]
                assert ws.receive_json()["state"] == "active_listening"
                _send_audio_frames(ws, 35)
                ws.send_json({"type": "session.pause", "ctrl_seq": 1})
                paused_seen = False
                for _ in range(20):
                    ev = ws.receive_json()
                    if ev.get("type") == "session.state" and ev.get("state") == "paused":
                        paused_seen = True
                        break
                assert paused_seen

                ws.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 2})
                events, frames = _receive_eval_turn(ws, ack=True, ack_seq=3)
                assert any(e.get("type") == "speech.metrics" for e in events)
                assert frames

                ws.send_json({"type": "session.end", "ctrl_seq": 4})
                assert ws.receive_json()["state"] == "ended"

        rec = store.get_session(sid)
        assert rec is not None
        assert rec["speech_eval_delivered"] is True
        assert rec["transcript"][0]["end_ms"] >= rec["transcript"][0]["at_ms"]


@pytest.mark.unit
def test_eval_failure_allows_retry_and_keeps_delivered_false_until_retry_succeeds(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        llm = _FailOnceLLM(worker, responses=["Strong recovery on the second try."])
        bundle = ModelBundle(
            worker=worker,
            vad=FakeVAD([0.9] * 6 + [0.05] * 40),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker, transcripts=("Testing evaluation retry behaviour.",)),
            llm=llm,
            tts=FakeTTS(worker),
        )
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            session_store=store,
            personas=load_personas(),
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                )
                sid = ws.receive_json()["session_id"]
                assert ws.receive_json()["state"] == "active_listening"
                _send_audio_frames(ws, 35)
                ws.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 1})

                errors = []
                for _ in range(40):
                    ev = ws.receive_json()
                    if ev.get("type") == "error":
                        errors.append(ev)
                    if ev.get("type") == "session.state" and ev.get("state") == "active_listening":
                        if errors:
                            break
                assert len(errors) == 1
                assert errors[0]["recoverable"] is True
                rec_after_fail = store.get_session(sid)
                assert rec_after_fail is not None
                assert rec_after_fail.get("speech_eval_delivered") is not True

                ws.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 2})
                events, frames = _receive_eval_turn(ws, ack=True, ack_seq=3)
                assert frames
                assert any(
                    e.get("type") == "transcript.final" and e.get("speaker") == "agent"
                    for e in events
                )

                ws.send_json({"type": "session.end", "ctrl_seq": 4})
                assert ws.receive_json()["state"] == "ended"

        assert llm.attempts == 2
        rec_final = store.get_session(sid)
        assert rec_final is not None
        assert rec_final["speech_eval_delivered"] is True


@pytest.mark.unit
def test_disconnect_mid_eval_in_memory_reconnect_reruns_eval_once(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=[
                "First sentence takes time. Second sentence follows. Third sentence closes.",
                "Resumed evaluation completed cleanly.",
            ],
        )
        tts = FakeTTS(worker, chunk_ms=40, chunks_per_word=4, chunk_delay_s=0.05)
        bundle = ModelBundle(
            worker=worker,
            vad=FakeVAD([0.9] * 6 + [0.05] * 40),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker, transcripts=("Disconnect mid evaluation speech.",)),
            llm=llm,
            tts=tts,
        )
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            grace_timeout_s=5.0,
            session_store=store,
            personas=load_personas(),
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws1:
                ws1.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                )
                sid = ws1.receive_json()["session_id"]
                assert ws1.receive_json()["state"] == "active_listening"
                _send_audio_frames(ws1, 35)
                ws1.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 1})
                for _ in range(30):
                    raw = ws1.receive()
                    if raw.get("bytes") is not None:
                        break

            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws2:
                ws2.send_json(
                    {
                        "type": "session.hello",
                        "mode": "resume",
                        "session_mode": "toastmasters",
                        "session_id": sid,
                    }
                )
                welcome = ws2.receive_json()
                assert welcome["session_id"] == sid
                events, frames = _receive_eval_turn(ws2, ack=True, ack_seq=2)
                assert any(e.get("type") == "speech.metrics" for e in events)
                assert frames
                ws2.send_json({"type": "session.end", "ctrl_seq": 3})
                assert ws2.receive_json()["state"] == "ended"

        rec = store.get_session(sid)
        assert rec is not None
        assert rec["speech_eval_delivered"] is True


@pytest.mark.unit
def test_end_session_mid_eval_commits_heard_prefix_and_produces_written_eval(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        llm = DevFakeLLM(worker)
        tts = FakeTTS(worker, chunk_ms=40, chunks_per_word=4, chunk_delay_s=0.05)
        bundle = ModelBundle(
            worker=worker,
            vad=FakeVAD([0.9] * 6 + [0.05] * 40),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(
                worker,
                transcripts=("We built a resilient city bus timetable that runs on time.",),
            ),
            llm=llm,
            tts=tts,
        )

        async def factory() -> ModelBundle:
            return bundle

        app = create_server_app(
            models_factory=factory,
            latency_log_path=tmp_path / "turns.jsonl",
            low_power_checker=lambda: False,
            session_token="tok",
            data_dir=tmp_path,
        )
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                )
                sid = ws.receive_json()["session_id"]
                assert ws.receive_json()["state"] == "active_listening"
                _send_audio_frames(ws, 35)
                ws.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 1})
                turn_id = 1
                for _ in range(40):
                    raw = ws.receive()
                    if raw.get("bytes") is not None:
                        frame = decode_frame(raw["bytes"])
                        turn_id = frame.turn_id
                        break
                ws.send_json(
                    {
                        "type": "tts.playback_ack",
                        "ctrl_seq": 2,
                        "turn_id": turn_id,
                        "played_ms": 200,
                        "last_chunk_idx": 0,
                    }
                )
                ws.send_json({"type": "session.end", "ctrl_seq": 3})
                ended = False
                for _ in range(40):
                    raw = ws.receive()
                    if raw.get("text") is None:
                        continue
                    ev = json.loads(raw["text"])
                    if ev.get("type") == "session.state" and ev.get("state") == "ended":
                        ended = True
                        break
                assert ended

            deadline = time.monotonic() + 10.0
            written = None
            while time.monotonic() < deadline:
                rec = store.get_session(sid)
                if rec and rec["written_evaluation"].get("status") == "done":
                    written = rec
                    break
                time.sleep(0.05)
            assert written is not None
            assert written.get("speech_eval_delivered") is not True
            agent_entries = [t for t in written["transcript"] if t["speaker"] == "agent"]
            assert len(agent_entries) == 1
            assert agent_entries[0]["status"] == "interrupted"
            assert written["written_evaluation"]["status"] == "done"


@pytest.mark.unit
def test_very_long_speech_trims_middle_with_ephemeral_note() -> None:
    long_history = [
        {"role": "user", "content": f"Segment {i}: " + ("word " * 120)} for i in range(60)
    ]
    metrics = {"total_words": 7200, "words_per_minute": 140.0}
    instruction, prompt_messages, trimmed = build_spoken_evaluation_prompt(
        system_prompt="You are a Toastmasters evaluator.",
        history=long_history,
        metrics=metrics,
        token_budget=400,
    )
    assert trimmed is True
    assert TRIMMED_SPEECH_NOTE in instruction
    assert prompt_messages is not None
    assert prompt_messages[0]["role"] == "system"
    assert "turns omitted]" in prompt_messages[1]["content"]
    assert TRIMMED_SPEECH_NOTE in prompt_messages[2]["content"]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(port: int, proc: subprocess.Popen[str], timeout_s: float = 15.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"server exited early ({proc.returncode}): {out}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    break
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.05)
    else:
        raise TimeoutError("server did not become ready")
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2.0) as resp:
        cookie_hdr = resp.headers.get("Set-Cookie", "")
        return cookie_hdr.split("va_session=", 1)[1].split(";", 1)[0]


def _make_speech_pcm(seconds: float, *, voiced: bool) -> bytes:
    samples = int(16000 * seconds)
    if not voiced:
        return b"\x00\x00" * samples
    t = np.arange(samples, dtype=np.float64) / 16000.0
    wave = np.sin(2.0 * np.pi * 440.0 * t) * 12000.0
    return wave.astype("<i2").tobytes()


def _send_pcm(ws, pcm: bytes, seq_start: int) -> int:
    seq = seq_start
    chunk_bytes = 512 * 2
    for offset in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset : offset + chunk_bytes]
        if len(chunk) < chunk_bytes:
            chunk = chunk + b"\x00" * (chunk_bytes - len(chunk))
        seq += 1
        ws.send(
            encode_frame(
                AudioFrame(
                    msg_type=MSG_AUDIO_UP,
                    flags=0,
                    turn_id=0,
                    seq=seq,
                    ts_ms=seq * 32,
                    pcm=chunk,
                )
            )
        )
    return seq


@pytest.mark.unit
def test_fake_models_cross_process_toastmasters_long_pause_counted(tmp_path: Path) -> None:
    port = _pick_free_port()
    env = {**os.environ, "VOICE_AGENT_DATA_DIR": str(tmp_path)}
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "voice_agent.app_main",
            "--port",
            str(port),
            "--fake-models",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        token = _wait_ready(port, proc)
        headers = {
            "Origin": f"http://127.0.0.1:{port}",
            "Cookie": f"va_session={token}",
        }
        with connect(f"ws://127.0.0.1:{port}/ws", additional_headers=headers) as ws:
            ws.send(
                json.dumps(
                    {
                        "type": "session.hello",
                        "mode": "new",
                        "session_mode": "toastmasters",
                        "mode_config": {"preset": "tm_topics"},
                    }
                )
            )
            assert json.loads(ws.recv())["type"] == "session.welcome"
            assert json.loads(ws.recv())["state"] == "active_listening"

            seq = _send_pcm(
                ws,
                _make_speech_pcm(0.25, voiced=True) + _make_speech_pcm(0.75, voiced=False),
                0,
            )
            while True:
                ev = json.loads(ws.recv())
                if ev.get("type") == "transcript.final" and ev.get("speaker") == "user":
                    break

            time.sleep(2.3)
            seq = _send_pcm(ws, _make_speech_pcm(0.2, voiced=False), seq)
            seq = _send_pcm(
                ws,
                _make_speech_pcm(0.25, voiced=True) + _make_speech_pcm(0.75, voiced=False),
                seq,
            )
            while True:
                ev = json.loads(ws.recv())
                if ev.get("type") == "transcript.final" and ev.get("speaker") == "user":
                    break

            ws.send(
                json.dumps(
                    {"type": "toastmasters.finish_speech", "ctrl_seq": 1, "last_audio_seq": seq}
                )
            )
            metrics = None
            for _ in range(100):
                raw = ws.recv()
                if isinstance(raw, bytes):
                    continue
                ev = json.loads(raw)
                if ev.get("type") == "speech.metrics":
                    metrics = ev["metrics"]
                    break
            assert metrics is not None
            assert metrics["pauses_measured"] is True
            assert metrics["long_pauses"] >= 1
            assert len(metrics["pause_positions_ms"]) >= 1
            assert metrics["target_window"] == {"min_s": 60, "max_s": 120}

            ws.send(json.dumps({"type": "session.end", "ctrl_seq": 2, "last_audio_seq": seq}))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
