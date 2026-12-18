import os

import pytest

from voice_agent.audio.fsync import full_fsync

pytestmark = pytest.mark.unit


def test_full_fsync_on_regular_file(tmp_path):
    path = tmp_path / "a.bin"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT)
    try:
        os.write(fd, b"x")
        full_fsync(fd)
    finally:
        os.close(fd)
    assert path.read_bytes() == b"x"
