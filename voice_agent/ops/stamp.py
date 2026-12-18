import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from voice_agent.ops.power import ac_block, power_source_line, read_pmset

_PACKAGES = (
    "mlx",
    "mlx-lm",
    "mlx-audio",
    "parakeet-mlx",
    "kokoro-onnx",
    "onnxruntime",
    "silero-vad",
    "huggingface-hub",
    "numpy",
    "psycopg",
    "soxr",
)
RESULTS_DIR = Path(__file__).resolve().parents[2] / "bench" / "results"


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def macos_build() -> str:
    result = subprocess.run(["sw_vers"], capture_output=True, text=True, check=True)
    return " ".join(result.stdout.split())


def stamp() -> dict:
    return {
        "timestamp": time.strftime("%Y%m%dT%H%M%S%z"),
        "macos": macos_build(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "pmset_ps_source": power_source_line(read_pmset("-g", "ps")),
        "pmset_custom_ac_block": ac_block(read_pmset("-g", "custom")),
    }


def write_result(name: str, payload: dict) -> Path:
    stamped = {"stamp": stamp(), **payload}
    path = RESULTS_DIR / f"{name}-{stamped['stamp']['timestamp']}.json"
    path.write_text(json.dumps(stamped, indent=2) + "\n")
    return path
