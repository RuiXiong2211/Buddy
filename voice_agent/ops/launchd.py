import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from xml.sax.saxutils import escape

SERVER_LABEL = "com.voice-agent.server"
BACKUP_LABEL = "com.voice-agent.backup"
DEFAULT_SERVICE_PORT = 8766
TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "deploy" / "launchd"
_TOKEN = re.compile(r"@([A-Z_]+)@")


def render_plist(template: str, values: Mapping[str, str]) -> str:
    return _TOKEN.sub(lambda match: escape(values[match.group(1)]), template)


def plist_values(*, uv: str, repo: Path, home: Path, port: int) -> dict[str, str]:
    uv_dir = str(Path(uv).parent)
    path = ":".join(
        dict.fromkeys([uv_dir, "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"])
    )
    return {
        "UV": uv,
        "REPO": str(repo),
        "HOME": str(home),
        "LOG_DIR": str(home / "Library" / "Logs" / "voice-agent"),
        "PORT": str(port),
        "PATH": path,
    }


def render_label(label: str, values: Mapping[str, str], template_dir: Path = TEMPLATE_DIR) -> str:
    template = (template_dir / f"{label}.plist").read_text(encoding="utf-8")
    return render_plist(template, values)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a Buddy launchd plist")
    parser.add_argument("label", choices=(SERVER_LABEL, BACKUP_LABEL))
    parser.add_argument("--uv", required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--port", type=int, default=DEFAULT_SERVICE_PORT)
    args = parser.parse_args(argv)
    values = plist_values(uv=args.uv, repo=args.repo, home=args.home, port=args.port)
    sys.stdout.write(render_label(args.label, values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
