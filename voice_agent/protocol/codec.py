import struct
from dataclasses import dataclass

MAGIC = 0xA1
HEADER_SIZE = 16
MSG_AUDIO_UP = 0x01
MSG_AUDIO_DOWN = 0x02
FLAG_24KHZ = 0x0001
FLAG_END_OF_TURN = 0x0002

_VALID_MSG_TYPES = frozenset((MSG_AUDIO_UP, MSG_AUDIO_DOWN))
_KNOWN_FLAGS = FLAG_24KHZ | FLAG_END_OF_TURN
_HEADER = struct.Struct(">BBHIII")
_MAX_U32 = 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class AudioFrame:
    msg_type: int
    flags: int
    seq: int
    turn_id: int
    ts_ms: int
    pcm: bytes

    @property
    def sample_rate(self) -> int:
        return 24000 if (self.flags & FLAG_24KHZ) else 16000

    @property
    def end_of_turn(self) -> bool:
        return bool(self.flags & FLAG_END_OF_TURN)


def _validate_fields(
    msg_type: int,
    flags: int,
    seq: int,
    turn_id: int,
    ts_ms: int,
    pcm_len: int,
) -> None:
    if msg_type not in _VALID_MSG_TYPES:
        raise ValueError(f"invalid msg_type: {msg_type:#x}")
    if flags < 0 or (flags & ~_KNOWN_FLAGS):
        raise ValueError(f"invalid flags: {flags:#x}")
    for name, value in (("seq", seq), ("turn_id", turn_id), ("ts_ms", ts_ms)):
        if value < 0 or value > _MAX_U32:
            raise ValueError(f"{name} out of uint32 range: {value}")
    if pcm_len % 2 != 0:
        raise ValueError(f"pcm byte length must be even, got {pcm_len}")


def encode_frame(frame: AudioFrame) -> bytes:
    _validate_fields(
        frame.msg_type,
        frame.flags,
        frame.seq,
        frame.turn_id,
        frame.ts_ms,
        len(frame.pcm),
    )
    header = _HEADER.pack(
        MAGIC,
        frame.msg_type,
        frame.flags,
        frame.seq,
        frame.turn_id,
        frame.ts_ms,
    )
    return header + frame.pcm


def decode_frame(data: bytes | bytearray | memoryview) -> AudioFrame:
    view = memoryview(data)
    if len(view) < HEADER_SIZE:
        raise ValueError(f"frame too short: {len(view)} bytes")
    magic, msg_type, flags, seq, turn_id, ts_ms = _HEADER.unpack_from(view, 0)
    if magic != MAGIC:
        raise ValueError(f"invalid magic: {magic:#x}")
    pcm = bytes(view[HEADER_SIZE:])
    _validate_fields(msg_type, flags, seq, turn_id, ts_ms, len(pcm))
    return AudioFrame(
        msg_type=msg_type,
        flags=flags,
        seq=seq,
        turn_id=turn_id,
        ts_ms=ts_ms,
        pcm=pcm,
    )
