import json
from pathlib import Path

import pytest

from voice_agent.protocol.codec import (
    FLAG_24KHZ,
    FLAG_END_OF_TURN,
    MSG_AUDIO_DOWN,
    MSG_AUDIO_UP,
    AudioFrame,
    decode_frame,
    encode_frame,
)

pytestmark = pytest.mark.unit

VECTORS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "codec_vectors.json"
VECTORS = json.loads(VECTORS_PATH.read_text())


@pytest.mark.parametrize("vector", VECTORS["valid"], ids=lambda v: v["name"])
def test_golden_vectors_encode_and_decode(vector):
    spec = vector["frame"]
    frame = AudioFrame(
        msg_type=spec["msg_type"],
        flags=spec["flags"],
        seq=spec["seq"],
        turn_id=spec["turn_id"],
        ts_ms=spec["ts_ms"],
        pcm=bytes.fromhex(spec["pcm_hex"]),
    )
    wire = bytes.fromhex(vector["wire_hex"])
    assert encode_frame(frame) == wire
    assert decode_frame(wire) == frame


@pytest.mark.parametrize("vector", VECTORS["invalid"], ids=lambda v: v["name"])
def test_golden_vectors_reject_invalid_wire(vector):
    with pytest.raises(ValueError):
        decode_frame(bytes.fromhex(vector["wire_hex"]))


def test_frame_flag_properties():
    up = AudioFrame(MSG_AUDIO_UP, 0, 1, 0, 0, b"\x00\x00")
    assert up.sample_rate == 16000
    assert not up.end_of_turn
    down = AudioFrame(MSG_AUDIO_DOWN, FLAG_24KHZ | FLAG_END_OF_TURN, 2, 1, 10, b"")
    assert down.sample_rate == 24000
    assert down.end_of_turn


@pytest.mark.parametrize(
    "frame",
    [
        AudioFrame(0x03, 0, 0, 0, 0, b""),
        AudioFrame(MSG_AUDIO_UP, 0x0004, 0, 0, 0, b""),
        AudioFrame(MSG_AUDIO_UP, 0, -1, 0, 0, b""),
        AudioFrame(MSG_AUDIO_UP, 0, 0x100000000, 0, 0, b""),
        AudioFrame(MSG_AUDIO_UP, 0, 0, 0, 0, b"\x01"),
    ],
)
def test_encode_rejects_invalid_fields(frame):
    with pytest.raises(ValueError):
        encode_frame(frame)
