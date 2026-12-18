import os
import struct
from pathlib import Path

HEADER_BYTES = 44
SAMPLE_BYTES = 2
FILE_MODE = 0o600
_RIFF = struct.Struct("<4sI4s4sIHHIIHH4sI")


def wav_header(data_bytes: int, rate: int, channels: int = 1) -> bytes:
    block = channels * SAMPLE_BYTES
    return _RIFF.pack(
        b"RIFF",
        36 + data_bytes,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        rate,
        rate * block,
        block,
        16,
        b"data",
        data_bytes,
    )


def parse_wav_header(raw: bytes) -> tuple[int, int] | None:
    if len(raw) < HEADER_BYTES:
        return None
    fields = _RIFF.unpack(raw[:HEADER_BYTES])
    if (fields[0], fields[2], fields[3], fields[11]) != (b"RIFF", b"WAVE", b"fmt ", b"data"):
        return None
    return fields[7], fields[6]


def open_new_wav(path: Path, rate: int) -> int:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
    try:
        os.write(fd, wav_header(0, rate))
    except BaseException:
        os.close(fd)
        raise
    return fd


def rewrite_header(fd: int, samples: int, rate: int) -> None:
    os.pwrite(fd, wav_header(samples * SAMPLE_BYTES, rate), 0)


def repair_wav(path: Path, fallback_rate: int) -> int | None:
    size = path.stat().st_size
    if size < HEADER_BYTES:
        return None
    with path.open("rb") as fh:
        parsed = parse_wav_header(fh.read(HEADER_BYTES))
    rate = parsed[0] if parsed is not None else fallback_rate
    samples = (size - HEADER_BYTES) // SAMPLE_BYTES
    fd = os.open(path, os.O_WRONLY)
    try:
        os.ftruncate(fd, HEADER_BYTES + samples * SAMPLE_BYTES)
        rewrite_header(fd, samples, rate)
    finally:
        os.close(fd)
    return samples
