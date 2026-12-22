"""One-time import of legacy ``memory_entries`` into memory v2 fact nodes.

Memory v2 stores everything in ``nodes`` / ``edges``. A database written by
memory v1 still keeps its facts in ``memory_entries``, which v2 recall cannot
see. This script copies those rows over as ``fact`` nodes, preserving id,
content, topic, keywords, with_whom, happened_at, and created_at (from
``recorded_at``).

v1 notice was append-only, so the old table often holds near-duplicate
facts. By default the import collapses those first (same or near-same wording,
or one content contained in another), keeps the most complete row, and merges
the keywords. Continuity rows (``session_scene`` / ``session_summary``) are
never deduplicated against each other or facts. Pass ``--no-dedupe`` for a
plain 1:1 copy.

Dry run by default; ``--apply`` backs up the database first::

    python scripts/migrate_memory_v1_to_v2.py
    python scripts/migrate_memory_v1_to_v2.py --apply

Safe to re-run: ids that already exist in ``nodes`` are skipped.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.memory import DEFAULT_DB_PATH, Node, SQLite  # noqa: E402

CONTINUITY_TOPICS = ("session_scene", "session_summary")

_WORD = re.compile(r"[a-z0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
_DUP_JACCARD = 0.85


def _backup_path(db: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return db.with_name(f"{db.name}.v1-bak-{stamp}")


def read_legacy_entries(db: Path) -> list[dict[str, Any]]:
    """Rows from ``memory_entries`` ordered by happened_at; empty when absent."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        try:
            rows = conn.execute(
                "SELECT * FROM memory_entries ORDER BY happened_at, id"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [dict(row) for row in rows]
    finally:
        conn.close()


def existing_node_ids(db: Path) -> set[str]:
    """Ids already present in v2 ``nodes``; empty when the table is absent."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        try:
            rows = conn.execute("SELECT id FROM nodes").fetchall()
        except sqlite3.OperationalError:
            return set()
        return {row[0] for row in rows}
    finally:
        conn.close()


def _tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def _is_duplicate(a: str, b: str) -> bool:
    """True for same wording, token-set containment, or near-same wording."""
    ta, tb = set(_tokens(a)), set(_tokens(b))
    if not ta or not tb:
        norm_a = " ".join((a or "").lower().split())
        norm_b = " ".join((b or "").lower().split())
        return bool(norm_a) and norm_a == norm_b
    if ta == tb or ta <= tb or tb <= ta:
        return True
    return len(ta & tb) / len(ta | tb) >= _DUP_JACCARD


def dedupe_entries(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], list[dict[str, Any]]]]]:
    """Collapse near-duplicate fact rows.

    Returns ``(kept_rows, merges)`` where each merge is ``(kept, dropped)``.
    The kept row is the one with the most tokens (ties: latest happened_at);
    its keywords become the union of the group's keywords.
    """
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for i, row in enumerate(rows):
        if row.get("topic") in CONTINUITY_TOPICS:
            continue
        for j in range(i + 1, len(rows)):
            other = rows[j]
            if other.get("topic") in CONTINUITY_TOPICS:
                continue
            if _is_duplicate(row["content"], other["content"]):
                union(i, j)

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[find(index)].append(row)

    kept: list[dict[str, Any]] = []
    merges: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for group in groups.values():
        if len(group) == 1:
            kept.append(group[0])
            continue
        best = max(
            group,
            key=lambda row: (
                len(_tokens(row["content"])),
                row.get("happened_at") or "",
            ),
        )
        merged = dict(best)
        keywords: list[str] = []
        for row in sorted(group, key=lambda row: row.get("happened_at") or ""):
            for keyword in (row.get("keywords") or "").split():
                if keyword not in keywords:
                    keywords.append(keyword)
        merged["keywords"] = " ".join(keywords)
        kept.append(merged)
        merges.append((merged, [row for row in group if row["id"] != best["id"]]))
    return kept, merges


def _to_node(row: dict[str, Any]) -> Node:
    keywords = tuple(k for k in (row.get("keywords") or "").split() if k)
    return Node(
        id=row["id"],
        type="fact",
        content=row["content"],
        created_at=row.get("recorded_at") or row["happened_at"],
        topic=row.get("topic"),
        keywords=keywords,
        with_whom=row.get("with_whom"),
        happened_at=row.get("happened_at"),
    )


def migrate(db: Path, *, apply: bool, backup: bool = True, dedupe: bool = True) -> int:
    if not db.exists():
        print(f"no database at {db}", file=sys.stderr)
        return 1

    rows = read_legacy_entries(db)
    kept, merges = dedupe_entries(rows) if dedupe else (rows, [])
    existing = existing_node_ids(db)
    pending = [row for row in kept if row["id"] not in existing]

    print(f"database: {db}")
    print(f"legacy memory_entries: {len(rows)}")
    if dedupe:
        print(f"  deduped facts: {len(kept)} ({len(rows) - len(kept)} dropped)")
        for keep_row, dropped in merges:
            print(f"  keep {keep_row['id'][:8]} {keep_row['content'][:80]!r}")
            print(f"    drop {[row['id'][:8] for row in dropped]}")
    print(f"  already in nodes: {len(kept) - len(pending)}")
    print(f"  to import as fact nodes: {len(pending)}")
    for row in pending:
        preview = " ".join(str(row["content"]).split())[:80]
        print(f"  - {row['id']} topic={row.get('topic')!r} {preview!r}")

    if not apply:
        print("\ndry run; pass --apply to write")
        return 0

    if backup:
        target = _backup_path(db)
        shutil.copy2(db, target)
        print(f"\nbackup: {target}")

    store = SQLite(db)
    try:
        for row in pending:
            store.insert_node(_to_node(row))
    finally:
        store.close()
    print(f"imported {len(pending)} fact nodes")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--apply", action="store_true", help="write the import")
    parser.add_argument(
        "--no-backup", action="store_true", help="skip the backup copy with --apply"
    )
    parser.add_argument(
        "--no-dedupe", action="store_true", help="plain 1:1 copy of legacy rows"
    )
    args = parser.parse_args()
    return migrate(
        Path(args.db),
        apply=args.apply,
        backup=not args.no_backup,
        dedupe=not args.no_dedupe,
    )


if __name__ == "__main__":
    sys.exit(main())
