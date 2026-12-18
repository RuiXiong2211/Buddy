import argparse
from collections.abc import Sequence
from pathlib import Path

from voice_agent.search.index import SearchIndex
from voice_agent.storage.sessions import SessionStore


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild Buddy FTS5 search index")
    parser.add_argument("--data-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    store = SessionStore(args.data_dir)
    index = SearchIndex(store)
    count = index.rebuild()
    print(f"Rebuilt search index at {index.db_path} ({count} sessions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
