import json

import pytest

from bench.stt3_measure import main as stt3_main
from bench.stt3_measure import run_measurement

pytestmark = pytest.mark.unit


async def test_stt3_measure_fake_dry_run_produces_all_sections(tmp_path):
    latency_jsonl = tmp_path / "stt3-turns.jsonl"
    payload = await run_measurement(
        clip_path=tmp_path / "missing.wav",
        turns=5,
        asr_repeats=2,
        fake=True,
        latency_jsonl=latency_jsonl,
    )
    assert payload["task"] == "stt3"
    assert payload["mode"] == "fake"
    assert set(payload["qwen_asr_clips"]) == {"5s", "10s", "15s"}
    for key in ("5s", "10s", "15s"):
        assert payload["qwen_asr_clips"][key]["latency_ms"]["n"] == 2
    assert payload["injected_turns"]["requested_turns"] == 5
    assert payload["injected_turns"]["completed_turns"] == 5
    assert payload["injected_turns"]["end_of_speech_to_first_audio_ms"]["n"] == 5
    assert "swapouts" in payload["vm_delta"]
    assert "rss_sampler_peak_gb" in payload["memory_peak"]
    rows = [json.loads(line) for line in latency_jsonl.read_text().splitlines()]
    assert len(rows) == 5


def test_stt3_measure_cli_fake_dry_run_no_write(tmp_path, capsys):
    rc = stt3_main(
        [
            "--fake",
            "--no-write",
            "--turns",
            "3",
            "--asr-repeats",
            "1",
            "--clip",
            str(tmp_path / "none.wav"),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "fake"
    assert out["completed_turns"] == 3
