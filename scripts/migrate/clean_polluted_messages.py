"""Remove leaked prompt-context blocks from archived conversation messages.

A small model sometimes continues its own assistant turn by parroting the
``<session_state>`` / ``<recalled_context>`` sections, and that echo was
archived verbatim. This script plans a cleanup with the same firewall used at
runtime (``nacremancer.language.output_guard.strip_context_blocks``): the whole
block is removed and the normal assistant text before it is kept. Derived
memories (episodes/reflections) are never modified.

Dry run by default; ``--apply`` backs up the database first::

    python scripts/migrate/clean_polluted_messages.py
    python scripts/migrate/clean_polluted_messages.py --apply
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from nacremancer.language.output_guard import CONTEXT_BLOCK_TAGS, strip_context_blocks  # noqa: E402
from nacremancer.memory import default_db_path  # noqa: E402

_WORKING_STATE_FIELDS = (
    "topic",
    "active_project",
    "unresolved_question",
    "near_term_plan",
    "recent_context",
)


@dataclass(frozen=True)
class Row:
    id: str
    session_id: str
    sequence: int
    role: str
    before: str
    after: str


def _markers() -> list[str]:
    return [f"<{name}>" for name in CONTEXT_BLOCK_TAGS] + [
        f"</{name}>" for name in CONTEXT_BLOCK_TAGS
    ]


def _like_clause(column: str) -> tuple[str, list[str]]:
    markers = _markers()
    clause = " OR ".join(f"{column} LIKE ?" for _ in markers)
    return clause, [f"%{marker}%" for marker in markers]


def find_polluted_messages(conn: sqlite3.Connection) -> list[Row]:
    """Rows containing an injected block, with the cleaned replacement text."""
    clause, params = _like_clause("content")
    rows = conn.execute(
        "SELECT id, session_id, sequence, role, content FROM messages "
        f"WHERE {clause} ORDER BY created_at, sequence",
        params,
    ).fetchall()
    return [
        Row(
            id=row[0],
            session_id=row[1],
            sequence=row[2],
            role=row[3],
            before=row[4],
            after=strip_context_blocks(row[4]).strip(),
        )
        for row in rows
    ]


def _count_like(conn: sqlite3.Connection, table: str, column: str) -> int:
    clause, params = _like_clause(column)
    try:
        (count,) = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {clause}", params
        ).fetchone()
    except sqlite3.OperationalError:
        return 0
    return count


def _report_other_tables(conn: sqlite3.Connection) -> None:
    memories = _count_like(conn, "memories", "content")
    print(f"\nother tables (reported, never modified):")
    print(f"  memories with block markers: {memories}")
    state_rows = 0
    for field in _WORKING_STATE_FIELDS:
        state_rows += _count_like(conn, "working_state", field)
    print(f"  working_state fields with block markers: {state_rows}")


def _backup_path(db: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return db.with_name(f"{db.name}.bak-{stamp}")


def clean(db: Path, *, apply: bool, backup: bool = True) -> int:
    if not db.exists():
        print(f"no database at {db}", file=sys.stderr)
        return 1

    mode = "rw" if apply else "ro"
    conn = sqlite3.connect(f"file:{db}?mode={mode}", uri=True)
    try:
        rows = find_polluted_messages(conn)
        planned = [row for row in rows if row.after.strip()]
        emptied = [row for row in rows if not row.after.strip()]

        print(f"database: {db}")
        print(f"polluted messages: {len(rows)}")
        print(f"  would clean: {len(planned)}")
        print(f"  skipped (nothing left after stripping): {len(emptied)}")
        for row in planned:
            print(
                f"  {row.session_id} seq={row.sequence} {row.role}: "
                f"{len(row.before)} -> {len(row.after)} chars"
            )
            preview = " ".join(row.after.split())
            print(f"    kept: {preview[:100]!r}")
        for row in emptied:
            print(
                f"  SKIP {row.session_id} seq={row.sequence} {row.role}: "
                "only block content"
            )

        _report_other_tables(conn)

        if not apply:
            print("\ndry run: no changes written (pass --apply to clean)")
            return 0

        if backup:
            target = _backup_path(db)
            shutil.copy2(db, target)
            print(f"\nbackup: {target}")

        with conn:
            conn.executemany(
                "UPDATE messages SET content = ? WHERE id = ?",
                [(row.after, row.id) for row in planned],
            )
        print(f"updated {len(planned)} messages")
        return 0
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(default_db_path()))
    parser.add_argument(
        "--apply", action="store_true", help="write changes after backing up"
    )
    parser.add_argument(
        "--no-backup", action="store_true", help="skip the backup copy with --apply"
    )
    args = parser.parse_args(argv)
    return clean(Path(args.db), apply=args.apply, backup=not args.no_backup)


if __name__ == "__main__":
    raise SystemExit(main())
