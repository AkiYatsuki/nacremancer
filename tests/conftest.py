"""Shared test helpers: SQLite failure injection and row queries."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pytest

from nacremancer.persona import EXAMPLE_PERSONA_DIR, clear_cache


@pytest.fixture(autouse=True)
def _use_example_persona(monkeypatch):
    """Make tests deterministic and independent of any local persona dir."""
    monkeypatch.setenv("NACRE_PERSONA", str(EXAMPLE_PERSONA_DIR))
    clear_cache()
    yield
    clear_cache()


@contextmanager
def _fail_sqlite_insert(
    path: str | Path, table: str, *, message: str = "forced failure"
):
    trigger = f"fail_insert_{table}"
    with sqlite3.connect(path) as conn:
        conn.execute(
            f"CREATE TRIGGER {trigger} BEFORE INSERT ON {table} "
            f"BEGIN SELECT RAISE(ABORT, '{message}'); END"
        )
    try:
        yield
    finally:
        with sqlite3.connect(path) as conn:
            conn.execute(f"DROP TRIGGER IF EXISTS {trigger}")


@pytest.fixture
def fail_sqlite_insert():
    return _fail_sqlite_insert


@pytest.fixture
def dream_request_statuses():
    def _statuses(path: str | Path) -> list[tuple[str, int]]:
        with sqlite3.connect(path) as conn:
            return conn.execute(
                "SELECT status, trigger_checkpoint FROM dream_requests ORDER BY rowid"
            ).fetchall()

    return _statuses
