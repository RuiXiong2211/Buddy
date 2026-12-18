import plistlib
import subprocess
from pathlib import Path

import pytest

from voice_agent.ops.launchd import (
    BACKUP_LABEL,
    SERVER_LABEL,
    plist_values,
    render_label,
    render_plist,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]


def render(label: str, **overrides) -> dict:
    values = plist_values(
        uv=overrides.get("uv", "/opt/tools/bin/uv"),
        repo=Path(overrides.get("repo", "/work/voice-agent")),
        home=Path(overrides.get("home", "/Users/tester")),
        port=overrides.get("port", 8766),
    )
    return plistlib.loads(render_label(label, values).encode())


def test_server_plist_restarts_only_after_failure_and_does_not_run_at_load():
    plist = render(SERVER_LABEL)
    assert plist["Label"] == SERVER_LABEL
    assert plist["KeepAlive"] == {"SuccessfulExit": False}
    assert plist["ThrottleInterval"] == 10
    assert plist["RunAtLoad"] is False
    assert plist["WorkingDirectory"] == "/work/voice-agent"
    assert plist["EnvironmentVariables"]["HF_HUB_OFFLINE"] == "1"


def test_server_plist_runs_the_module_through_the_resolved_uv_on_the_port():
    plist = render(SERVER_LABEL, uv="/custom/uv", port=8801)
    args = plist["ProgramArguments"]
    assert args[0] == "/custom/uv"
    assert args[-4:] == ["-m", "voice_agent", "--port", "8801"]
    assert plist["EnvironmentVariables"]["PATH"].startswith("/custom:")


def test_server_plist_logs_under_the_user_log_dir():
    plist = render(SERVER_LABEL, home="/Users/tester")
    assert plist["StandardOutPath"] == "/Users/tester/Library/Logs/voice-agent/server.out.log"
    assert plist["StandardErrorPath"] == "/Users/tester/Library/Logs/voice-agent/server.err.log"


def test_backup_plist_runs_daily_at_0330():
    plist = render(BACKUP_LABEL)
    assert plist["Label"] == BACKUP_LABEL
    assert plist["StartCalendarInterval"] == {"Hour": 3, "Minute": 30}
    assert plist["RunAtLoad"] is False
    assert plist["ProgramArguments"][-2:] == ["voice_agent.ops.backup", "create"]
    assert "KeepAlive" not in plist


def test_values_are_xml_escaped():
    plist = render(SERVER_LABEL, repo="/work/a&b <c>")
    assert plist["WorkingDirectory"] == "/work/a&b <c>"


def test_unknown_token_is_an_error():
    with pytest.raises(KeyError):
        render_plist("@MISSING@", {})


def test_templates_have_no_unrendered_tokens():
    values = plist_values(uv="/u/uv", repo=Path("/r"), home=Path("/h"), port=1)
    for label in (SERVER_LABEL, BACKUP_LABEL):
        assert "@" not in render_label(label, values)


def run_service(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    calls = tmp_path / "launchctl.calls"
    fake = bin_dir / "launchctl"
    fake.write_text(f'#!/bin/sh\necho "$@" >> "{calls}"\nexit 1\n')
    fake.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
        "UV_BIN": "/opt/tools/bin/uv",
    }
    return subprocess.run(
        ["bash", str(REPO / "scripts" / "service.sh"), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_service_print_renders_without_touching_launchctl_or_disk(tmp_path):
    result = run_service(tmp_path, "--print", "--port", "8805", "install")
    assert result.returncode == 0, result.stderr
    plist = plistlib.loads(result.stdout.encode())
    assert plist["ProgramArguments"][0] == "/opt/tools/bin/uv"
    assert plist["ProgramArguments"][-1] == "8805"
    assert plist["StandardOutPath"].startswith(str(tmp_path / "home"))
    assert not (tmp_path / "launchctl.calls").exists()
    assert not (tmp_path / "home").exists()


def test_service_print_backup(tmp_path):
    result = run_service(tmp_path, "--print", "install-backup")
    assert result.returncode == 0, result.stderr
    assert plistlib.loads(result.stdout.encode())["Label"] == BACKUP_LABEL
    assert not (tmp_path / "launchctl.calls").exists()


def test_service_status_when_not_loaded(tmp_path):
    result = run_service(tmp_path, "status")
    assert result.returncode == 0
    assert "not loaded" in result.stdout


def test_service_rejects_unknown_command(tmp_path):
    result = run_service(tmp_path, "bogus")
    assert result.returncode == 64
