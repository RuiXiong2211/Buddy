import os
from typing import LiteralString

import psycopg

from voice_agent.ops.stamp import write_result


def scalar(conn: psycopg.Connection, query: LiteralString) -> str:
    row = conn.execute(query).fetchone()
    assert row is not None
    return row[0]


SETTINGS: tuple[LiteralString, ...] = (
    "fsync",
    "synchronous_commit",
    "full_page_writes",
    "wal_sync_method",
)


def show_settings(conn: psycopg.Connection) -> dict[str, str]:
    return {name: scalar(conn, f"SHOW {name}") for name in SETTINGS}


def trgm_installed(conn: psycopg.Connection) -> str | None:
    row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'pg_trgm'").fetchone()
    return row[0] if row else None


def installed_extensions(conn: psycopg.Connection) -> list[str]:
    return [row[0] for row in conn.execute("SELECT extname FROM pg_extension ORDER BY 1")]


def hba_rules(conn: psycopg.Connection) -> dict:
    try:
        rows = conn.execute(
            "SELECT line_number, type, database, user_name, address, auth_method, error "
            "FROM pg_hba_file_rules ORDER BY line_number"
        ).fetchall()
    except psycopg.errors.InsufficientPrivilege as exc:
        conn.rollback()
        return {"error": f"{type(exc).__name__}: {exc}".strip()}
    keys = ("line", "type", "database", "user", "address", "auth_method", "error")
    return {"rules": [dict(zip(keys, row, strict=True)) for row in rows]}


def main() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        info = conn.info
        result = {
            "connection": {
                "host": info.host,
                "port": info.port,
                "user": info.user,
                "dbname": info.dbname,
            },
            "server_version": scalar(conn, "SHOW server_version"),
            "settings": show_settings(conn),
            "pg_trgm_version": trgm_installed(conn),
            "extensions": installed_extensions(conn),
            "pg_hba_file_rules": hba_rules(conn),
        }
    print(write_result("pg-setup", result))


if __name__ == "__main__":
    main()
