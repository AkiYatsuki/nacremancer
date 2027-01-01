"""One-time import of legacy ``memory_entries`` into memory v2 fact nodes.

Memory v2 stores everything in ``nodes`` / ``edges``. A database written by
memory v1 still keeps its facts in ``memory_entries``, which v2 recall cannot
see. This script copies those rows over as ``fact`` nodes, preserving id,
content, topic, keywords, with_whom, happened_at, and created_at (from
``recorded_at``).

v1 notice was append-only, so the old table can hold duplicate writes. By
default the import merges only rows whose normalized content is identical
(lowercased, whitespace collapsed), keeping the most recent row's metadata,
the union of keywords, and the earliest recorded timestamps. Semantic
overlaps and containment are kept as separate nodes; relating distinct
memories is dreaming's job, not migration's. Continuity rows
(``session_scene`` / ``session_summary``) are transient session handoff
state, not long-term memories, so they are skipped entirely. Pass
``--no-dedupe`` for a plain 1:1 copy of facts.

Dry run by default; ``--apply`` backs up the database first::

    python scripts/migrate/migrate_memory_v1_to_v2.py
    python scripts/migrate/migrate_memory_v1_to_v2.py --apply

Safe to re-run: ids that already exist in ``nodes`` are skipped.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from nacremancer.memory import default_db_path, Node, SQLite  # noqa: E402
from nacremancer.memory.topics import topic_from_label  # noqa: E402

CONTINUITY_TOPICS = ("session_scene", "session_summary")


def _normalize_content(text: str) -> str:
    """Lowercase and collapse whitespace for exact-duplicate comparison."""
    return " ".join((text or "").lower().split())


def _backup_path(db: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return db.with_name(f"{db.name}.v1-bak-{stamp}")


def _backup_database(db: Path, target: Path) -> None:
    """Write a consistent snapshot using SQLite's backup API."""
    source = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        destination = sqlite3.connect(target)
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()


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


def dedupe_entries(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], list[dict[str, Any]]]]]:
    """Merge only exact duplicate fact rows.

    Two facts are duplicates only when their normalized content is identical
    (lowercased, whitespace collapsed). Semantic overlap or containment is not
    merged. Continuity rows are skipped and never returned.

    Returns ``(kept_rows, merges)`` where each merge is ``(kept, dropped)``.
    The kept row is the most recently recorded one (metadata such as topic and
    with_whom); its keywords become the union of the group's keywords. v1
    ``happened_at`` is effectively a record time, so the merged node keeps the
    earliest ``happened_at`` and ``recorded_at`` in the group rather than the
    latest duplicate write time.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        if row.get("topic") in CONTINUITY_TOPICS:
            continue
        key = _normalize_content(row["content"])
        if key not in groups:
            order.append(key)
        groups[key].append(row)

    kept: list[dict[str, Any]] = []
    merges: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for key in order:
        group = groups[key]
        if len(group) == 1:
            kept.append(group[0])
            continue
        by_time = sorted(
            group,
            key=lambda row: row.get("recorded_at") or row.get("happened_at") or "",
        )
        canonical = by_time[-1]
        earliest = by_time[0]
        merged = dict(canonical)
        merged["happened_at"] = earliest.get("happened_at") or canonical.get(
            "happened_at"
        )
        merged["recorded_at"] = earliest.get("recorded_at") or earliest.get(
            "happened_at"
        )
        keywords: list[str] = []
        for row in by_time:
            for keyword in (row.get("keywords") or "").split():
                if keyword not in keywords:
                    keywords.append(keyword)
        merged["keywords"] = " ".join(keywords)
        kept.append(merged)
        merges.append((merged, [row for row in group if row["id"] != canonical["id"]]))
    return kept, merges


def _to_node(row: dict[str, Any], *, topic_id: str | None = None) -> Node:
    keywords = tuple(k for k in (row.get("keywords") or "").split() if k)
    return Node(
        id=row["id"],
        type="fact",
        content=row["content"],
        created_at=row.get("recorded_at") or row["happened_at"],
        topic_id=topic_id,
        keywords=keywords,
        with_whom=row.get("with_whom"),
        happened_at=row.get("happened_at"),
    )


def migrate(db: Path, *, apply: bool, backup: bool = True, dedupe: bool = True) -> int:
    if not db.exists():
        print(f"no database at {db}", file=sys.stderr)
        return 1

    rows = read_legacy_entries(db)
    facts = [row for row in rows if row.get("topic") not in CONTINUITY_TOPICS]
    skipped_continuity = len(rows) - len(facts)
    kept, merges = dedupe_entries(facts) if dedupe else (facts, [])
    existing = existing_node_ids(db)
    pending = [row for row in kept if row["id"] not in existing]

    print(f"database: {db}")
    print(f"legacy memory_entries: {len(rows)}")
    print(f"  skipped continuity: {skipped_continuity}")
    print(f"  facts: {len(facts)}")
    if dedupe:
        print(
            f"  after exact-duplicate merge: {len(kept)} "
            f"({len(facts) - len(kept)} dropped)"
        )
        for keep_row, dropped in merges:
            print(f"  keep {keep_row['id'][:8]} {keep_row['content'][:80]!r}")
            print(f"    drop {[row['id'][:8] for row in dropped]}")
    print(f"  already in nodes: {len(kept) - len(pending)}")
    print(f"  to import as fact nodes: {len(pending)}")
    for row in pending:
        preview = " ".join(str(row["content"]).split())[:80]
        print(f"  - {row['id']} topic={row.get('topic')!r} {preview!r}")

    if not apply:
        print(
            f"\ndry run; pass --apply to write "
            f"({len(pending)} facts, {skipped_continuity} continuity skipped)"
        )
        return 0

    if backup:
        target = _backup_path(db)
        _backup_database(db, target)
        print(f"\nbackup: {target}")

    store = SQLite(db)
    try:
        nodes: list[Node] = []
        for row in pending:
            topic = (
                topic_from_label(store, row.get("topic")) if row.get("topic") else None
            )
            nodes.append(
                _to_node(row, topic_id=topic.id if topic is not None else None)
            )
        store.insert_nodes(nodes)
    finally:
        store.close()
    print(f"imported {len(pending)} fact nodes")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(default_db_path()))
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
