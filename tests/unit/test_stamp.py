import json

import pytest

from voice_agent.ops import stamp as stamp_module

pytestmark = pytest.mark.unit


def test_stamp_has_required_fields(monkeypatch):
    outputs = {
        ("-g", "ps"): "Now drawing from 'AC Power'\n",
        ("-g", "custom"): "AC Power:\n powermode            2\n",
    }
    monkeypatch.setattr(stamp_module, "read_pmset", lambda *args: outputs[args])
    monkeypatch.setattr(stamp_module, "macos_build", lambda: "macOS 27 build X")
    result = stamp_module.stamp()
    assert result["pmset_ps_source"] == "Now drawing from 'AC Power'"
    assert "powermode            2" in result["pmset_custom_ac_block"]
    assert result["macos"] == "macOS 27 build X"
    assert "numpy" in result["packages"]


def test_write_result_adds_stamp(tmp_path, monkeypatch):
    monkeypatch.setattr(stamp_module, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(stamp_module, "stamp", lambda: {"timestamp": "T"})
    path = stamp_module.write_result("x", {"a": 1})
    assert json.loads(path.read_text()) == {"stamp": {"timestamp": "T"}, "a": 1}
