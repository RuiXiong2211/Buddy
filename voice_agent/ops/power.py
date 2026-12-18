import re
import subprocess
import sys

_KEY_VALUE = re.compile(r"^\s*(lowpowermode|powermode)\s+(\d+)\s*$")
_LOW_POWERMODE = 1


def read_pmset(*args: str) -> str:
    result = subprocess.run(["pmset", *args], capture_output=True, text=True, check=True)
    return result.stdout


def ac_block(custom_output: str) -> str:
    lines: list[str] = []
    in_block = False
    for line in custom_output.splitlines():
        if not line.startswith(" ") and line.strip():
            in_block = line.strip() == "AC Power:"
            continue
        if in_block:
            lines.append(line)
    return "\n".join(lines)


def power_source_line(ps_output: str) -> str:
    for line in ps_output.splitlines():
        if line.startswith("Now drawing from"):
            return line
    return ""


def low_power_mode_on(settings_output: str) -> bool:
    for line in settings_output.splitlines():
        match = _KEY_VALUE.match(line)
        if not match:
            continue
        key, value = match.group(1), int(match.group(2))
        if key == "powermode" and value == _LOW_POWERMODE:
            return True
        if key == "lowpowermode" and value != 0:
            return True
    return False


def bench_blockers(ps_output: str, custom_output: str) -> list[str]:
    blockers: list[str] = []
    if "'AC Power'" not in power_source_line(ps_output):
        blockers.append("not on AC power: plug in the charger")
    if low_power_mode_on(ac_block(custom_output)):
        blockers.append(
            "low power mode is active in the AC profile (powermode 1 or lowpowermode != 0)"
        )
    return blockers


def main() -> int:
    blockers = bench_blockers(read_pmset("-g", "ps"), read_pmset("-g", "custom"))
    for blocker in blockers:
        print(blocker, file=sys.stderr)
    return 2 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
