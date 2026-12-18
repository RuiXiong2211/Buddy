import pytest

from voice_agent.ops.power import (
    ac_block,
    bench_blockers,
    low_power_mode_on,
    power_source_line,
)

pytestmark = pytest.mark.unit

CUSTOM = """Battery Power:
 sleep                1
 powermode            0
AC Power:
 sleep                1
 powermode            {mode}
"""
AC_PS = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t80%; charging;"
BATTERY_PS = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t50%; discharging;"


def test_low_power_detected_from_powermode():
    assert low_power_mode_on(" powermode            1\n")


def test_low_power_detected_from_lowpowermode():
    assert low_power_mode_on(" lowpowermode        1\n")


@pytest.mark.parametrize(
    "text",
    [
        " powermode            0\n",
        " powermode            2\n",
        " lowpowermode         0\n",
        " powermode            2\n lowpowermode         0\n",
        "",
    ],
)
def test_other_modes_are_not_low_power(text):
    assert not low_power_mode_on(text)


def test_nonzero_lowpowermode_is_low_power():
    assert low_power_mode_on(" powermode            2\n lowpowermode         1\n")


def test_ac_block_ignores_battery_profile():
    block = ac_block(CUSTOM.format(mode=2))
    assert "powermode            2" in block
    assert "powermode            0" not in block


def test_power_source_line():
    assert power_source_line(AC_PS) == "Now drawing from 'AC Power'"


def test_no_blockers_when_plugged_in_and_not_low_power():
    assert bench_blockers(AC_PS, CUSTOM.format(mode=2)) == []


def test_battery_blocks():
    assert len(bench_blockers(BATTERY_PS, CUSTOM.format(mode=2))) == 1


def test_low_power_in_ac_profile_blocks():
    assert len(bench_blockers(AC_PS, CUSTOM.format(mode=1))) == 1
