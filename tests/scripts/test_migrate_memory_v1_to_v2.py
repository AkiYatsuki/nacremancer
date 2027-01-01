"""Tests for the one-time memory v1 -> v2 fact import script."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from nacremancer.memory import Node, SQLite
from scripts.migrate.migrate_memory_v1_to_v2 import dedupe_entries, migrate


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
        assert node.topic.name == "music"
        assert node.topic_id is not None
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


def test_dedupe_merges_exact_duplicates_only(tmp_path: Path):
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
        kept = store.get_node("d2")
        assert kept is not None
        assert kept.content == short
        assert set(kept.keywords) == {"companion", "grok"}
        # earliest record time, not the later duplicate write time
        assert kept.happened_at == "2026-12-07T10:00:00+00:00"
        assert kept.created_at == "2026-12-07T10:00:00+00:00"
        # containment is not merged
        assert store.get_node("d3") is not None
        assert store.get_node("d4") is not None
        assert len(store.recent(limit=10, types=("fact",))) == 3
    finally:
        store.close()

    # re-running is idempotent
    assert migrate(db, apply=True, backup=False) == 0
    store = SQLite(db, read_only=True)
    try:
        assert len(store.recent(limit=10, types=("fact",))) == 3
    finally:
        store.close()


def test_dedupe_normalizes_case_and_whitespace_only_not_wording():
    rows = [
        {
            "id": "n1",
            "content": "User likes jazz.",
            "topic": "music",
            "keywords": "jazz",
            "happened_at": "2026-12-07T10:00:00+00:00",
            "recorded_at": "2026-12-07T10:00:00+00:00",
        },
        {
            "id": "n2",
            "content": "  USER   likes\n jazz. ",
            "topic": "music",
            "keywords": "coltrane",
            "happened_at": "2026-12-07T10:01:00+00:00",
            "recorded_at": "2026-12-07T10:01:00+00:00",
        },
        {
            "id": "n3",
            "content": "User really likes jazz.",
            "topic": "music",
            "keywords": "",
            "happened_at": "2026-12-07T10:02:00+00:00",
            "recorded_at": "2026-12-07T10:02:00+00:00",
        },
    ]

    kept, merges = dedupe_entries(rows)

    assert {row["id"] for row in kept} == {"n2", "n3"}
    assert len(merges) == 1
    assert merges[0][0]["id"] == "n2"
    assert [row["id"] for row in merges[0][1]] == ["n1"]


def test_semantically_similar_facts_are_not_merged(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    _insert_rows(
        db,
        [
            (
                "s1",
                "User is anxious about an exam.",
                "exam",
                "exam",
                "subj_user",
                "2026-12-07T10:00:00+00:00",
                "2026-12-07T10:00:00+00:00",
            ),
            (
                "s2",
                "User is anxious about an upcoming exam.",
                "exam",
                "exam",
                "subj_user",
                "2026-12-07T10:01:00+00:00",
                "2026-12-07T10:01:00+00:00",
            ),
            (
                "s3",
                "User is anxious about an upcoming exam!",
                "exam",
                "exam",
                "subj_user",
                "2026-12-07T10:02:00+00:00",
                "2026-12-07T10:02:00+00:00",
            ),
        ],
    )

    assert migrate(db, apply=True, backup=False) == 0

    store = SQLite(db, read_only=True)
    try:
        for node_id in ("s1", "s2", "s3"):
            assert store.get_node(node_id) is not None
        assert len(store.recent(limit=10, types=("fact",))) == 3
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


def test_continuity_rows_are_skipped():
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
    assert ids == {"f1"}
    assert merges == []


def test_migrate_skips_continuity_rows(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    _insert_rows(
        db,
        [
            (
                "c1",
                "In the kitchen.",
                "session_scene",
                "",
                "subj_user",
                "2026-12-07T10:00:00+00:00",
                "2026-12-07T10:00:00+00:00",
            ),
            (
                "c2",
                "We talked about jazz.",
                "session_summary",
                "session summary",
                "subj_user",
                "2026-12-07T10:01:00+00:00",
                "2026-12-07T10:01:00+00:00",
            ),
            (
                "f1",
                "User likes jazz.",
                "music",
                "jazz",
                "subj_user",
                "2026-12-07T10:02:00+00:00",
                "2026-12-07T10:02:00+00:00",
            ),
        ],
    )

    assert migrate(db, apply=True, backup=False) == 0

    store = SQLite(db, read_only=True)
    try:
        assert store.get_node("c1") is None
        assert store.get_node("c2") is None
        assert store.get_node("f1") is not None
        assert [n.id for n in store.recent(limit=10, types=("fact",))] == ["f1"]
    finally:
        store.close()


def test_insert_nodes_is_one_transaction(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    store = SQLite(db)
    try:
        good = Node(
            id="a",
            type="fact",
            content="A",
            created_at="2026-12-07T10:00:00+00:00",
        )
        dup = Node(
            id="a",
            type="fact",
            content="B",
            created_at="2026-12-07T10:01:00+00:00",
        )
        with pytest.raises(sqlite3.IntegrityError):
            store.insert_nodes([good, dup])
        assert store.get_node("a") is None
    finally:
        store.close()
