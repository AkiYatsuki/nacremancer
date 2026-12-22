"""Tests for the one-time memory v1 -> v2 fact import script."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from brain.memory import SQLite
from scripts.migrate_memory_v1_to_v2 import dedupe_entries, migrate


def _insert_rows(path: Path, rows: list[tuple]) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE memory_entries (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            topic TEXT,
            keywords TEXT NOT NULL DEFAULT '',
            with_whom TEXT,
            happened_at TEXT NOT NULL,
            recorded_at TEXT NOT NULL
        );
        """
    )
    conn.executemany("INSERT INTO memory_entries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def _legacy_db(path: Path) -> None:
    _insert_rows(
        path,
        [
            (
                "m1",
                "User likes jazz.",
                "music",
                "jazz coltrane",
                "subj_user",
                "2026-12-07T10:00:00+00:00",
                "2026-12-07T10:00:01+00:00",
            ),
            (
                "m2",
                "We fixed the TTS cut-off.",
                "voice",
                "TTS",
                "subj_user",
                "2026-12-08T10:00:00+00:00",
                "2026-12-08T10:00:01+00:00",
            ),
        ],
    )


def test_dry_run_writes_nothing(tmp_path: Path, capsys):
    db = tmp_path / "memory.sqlite3"
    _legacy_db(db)

    assert migrate(db, apply=False) == 0

    assert "to import as fact nodes: 2" in capsys.readouterr().out
    conn = sqlite3.connect(db)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    conn.close()
    assert "nodes" not in tables


def test_apply_imports_facts_and_is_idempotent(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    _legacy_db(db)

    assert migrate(db, apply=True, backup=False) == 0

    store = SQLite(db, read_only=True)
    try:
        node = store.get_node("m1")
        assert node is not None
        assert node.type == "fact"
        assert node.content == "User likes jazz."
        assert node.topic == "music"
        assert node.keywords == ("jazz", "coltrane")
        assert node.with_whom == "subj_user"
        assert node.happened_at == "2026-12-07T10:00:00+00:00"
        assert node.created_at == "2026-12-07T10:00:01+00:00"
        assert store.get_node("m2") is not None
    finally:
        store.close()

    assert migrate(db, apply=True, backup=False) == 0
    store = SQLite(db, read_only=True)
    try:
        assert len(store.recent(limit=10, types=("fact",))) == 2
    finally:
        store.close()


def test_missing_legacy_table_imports_nothing(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    sqlite3.connect(db).close()

    assert migrate(db, apply=True, backup=False) == 0

    store = SQLite(db, read_only=True)
    try:
        assert store.recent(limit=10, types=("fact",)) == []
    finally:
        store.close()


def test_dedupe_collapses_near_duplicates_and_keeps_most_complete(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    short = "User is rebuilding an AI companion named Grok."
    long = (
        "User is rebuilding an AI companion named Grok. "
        "He has finished building her memory system."
    )
    _insert_rows(
        db,
        [
            (
                "d1",
                short,
                "project",
                "grok",
                "subj_user",
                "2026-12-07T10:00:00+00:00",
                "2026-12-07T10:00:00+00:00",
            ),
            (
                "d2",
                short,
                "project",
                "companion",
                "subj_user",
                "2026-12-07T10:01:00+00:00",
                "2026-12-07T10:01:00+00:00",
            ),
            (
                "d3",
                long,
                "project",
                "memory",
                "subj_user",
                "2026-12-07T10:02:00+00:00",
                "2026-12-07T10:02:00+00:00",
            ),
            (
                "d4",
                "User likes jazz.",
                "music",
                "jazz",
                "subj_user",
                "2026-12-07T10:03:00+00:00",
                "2026-12-07T10:03:00+00:00",
            ),
        ],
    )

    assert migrate(db, apply=True, backup=False) == 0

    store = SQLite(db, read_only=True)
    try:
        assert store.get_node("d1") is None
        assert store.get_node("d2") is None
        kept = store.get_node("d3")
        assert kept is not None
        assert set(kept.keywords) == {"companion", "grok", "memory"}
        assert store.get_node("d4") is not None
        assert len(store.recent(limit=10, types=("fact",))) == 2
    finally:
        store.close()


def test_no_dedupe_keeps_plain_copy(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    _insert_rows(
        db,
        [
            (
                "d1",
                "User likes jazz.",
                "music",
                "",
                "subj_user",
                "2026-12-07T10:00:00+00:00",
                "2026-12-07T10:00:00+00:00",
            ),
            (
                "d2",
                "User likes jazz.",
                "music",
                "",
                "subj_user",
                "2026-12-07T10:01:00+00:00",
                "2026-12-07T10:01:00+00:00",
            ),
        ],
    )

    assert migrate(db, apply=True, backup=False, dedupe=False) == 0

    store = SQLite(db, read_only=True)
    try:
        assert len(store.recent(limit=10, types=("fact",))) == 2
    finally:
        store.close()


def test_continuity_rows_are_never_deduplicated():
    rows = [
        {
            "id": "c1",
            "content": "In the kitchen.",
            "topic": "session_scene",
            "keywords": "",
            "happened_at": "2026-12-07T10:00:00+00:00",
        },
        {
            "id": "c2",
            "content": "In the kitchen.",
            "topic": "session_scene",
            "keywords": "",
            "happened_at": "2026-12-07T10:01:00+00:00",
        },
        {
            "id": "f1",
            "content": "In the kitchen.",
            "topic": "scene",
            "keywords": "",
            "happened_at": "2026-12-07T10:02:00+00:00",
        },
    ]

    kept, merges = dedupe_entries(rows)

    ids = {row["id"] for row in kept}
    assert ids == {"c1", "c2", "f1"}
    assert merges == []
