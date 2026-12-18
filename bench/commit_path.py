import math
import os
import statistics
import struct
import tempfile
import time
import uuid
from pathlib import Path

import psycopg
from psycopg import sql

from voice_agent.audio.fsync import full_fsync
from voice_agent.ops.stamp import write_result

ITERATIONS = 600
FRAME_BYTES = 640
HEADER_BYTES = 44


def percentiles(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    last = len(ordered) - 1
    return {
        "p50_ms": statistics.median(ordered),
        "p95_ms": ordered[round(0.95 * last)],
        "max_ms": ordered[-1],
        "mean_ms": statistics.fmean(ordered),
    }


def open_wav(path: Path) -> int:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    os.write(fd, b"\0" * HEADER_BYTES)
    return fd


def append_and_patch(fd: int, frame: bytes, pcm_bytes: int) -> None:
    os.pwrite(fd, frame, HEADER_BYTES + pcm_bytes - len(frame))
    os.pwrite(fd, struct.pack("<I", 36 + pcm_bytes), 4)
    os.pwrite(fd, struct.pack("<I", pcm_bytes), 40)


def timed(fn) -> float:
    start = time.perf_counter()
    fn()
    return (time.perf_counter() - start) * 1000


def one_iteration(
    fd: int, conn: psycopg.Connection, insert: sql.Composed, frame: bytes, i: int
) -> tuple[float, float, float]:
    append_ms = timed(lambda: append_and_patch(fd, frame, i * FRAME_BYTES))
    fsync_ms = timed(lambda: full_fsync(fd))
    insert_ms = timed(lambda: conn.execute(insert, (i,)))
    return append_ms, fsync_ms, insert_ms + timed(conn.commit)


def run_iterations(
    fd: int, conn: psycopg.Connection, insert: sql.Composed
) -> dict[str, list[float]]:
    frame = os.urandom(FRAME_BYTES)
    rows = [one_iteration(fd, conn, insert, frame, i) for i in range(1, ITERATIONS + 1)]
    names = ("wav_append", "full_fsync", "pg_commit")
    return {name: [row[k] for row in rows] for k, name in enumerate(names)}


def main() -> None:
    schema = f"bench_{uuid.uuid4().hex[:8]}"
    table = sql.Identifier(schema, "t")
    insert = sql.SQL("INSERT INTO {} (n) VALUES (%s)").format(table)
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, tempfile.TemporaryDirectory() as tmp:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        conn.execute(sql.SQL("CREATE TABLE {} (n int)").format(table))
        conn.commit()
        fd = open_wav(Path(tmp) / "bench.wav")
        try:
            steps = run_iterations(fd, conn, insert)
        finally:
            os.close(fd)
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
            conn.commit()
    combined = [math.fsum(parts) for parts in zip(*steps.values(), strict=True)]
    result = {
        "iterations": ITERATIONS,
        "frame_bytes": FRAME_BYTES,
        "tmpdir": tempfile.gettempdir(),
        "steps": {name: percentiles(values) for name, values in steps.items()},
        "combined": percentiles(combined),
        "raw_ms": {name: values for name, values in steps.items()},
    }
    print(write_result("commit-path", result))


if __name__ == "__main__":
    main()
