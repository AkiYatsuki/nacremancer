"""Tests for the initial Dream seeding script."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from nacremancer.memory import ChatDreamModel, DreamAction, Memory, SQLite
from scripts.ops.dream_init import (
    build_dream_model,
    fact_seed_ids,
    run_dream_init,
    seed_batches,
)


class _FinishModel:
    def __init__(self) -> None:
        self.calls = 0

    def decide(self, *, context, budget):
        self.calls += 1
        return DreamAction(action="finish", arguments={"reason": "done"})


def _seeded_memory(path: Path) -> Memory:
    memory = Memory(path)
    memory.remember("User likes jazz.", with_whom="subj_user")
    memory.remember("User is studying for the 408 exam.", with_whom="subj_user")
    memory.remember("User adopted a cat named Miso.", with_whom="subj_user")
    memory.remember(
        "In bed, talking with the user.",
        topic="session_scene",
        with_whom="subj_user",
    )
    return memory


def test_fact_seed_ids_exclude_continuity_topics(tmp_path: Path):
    path = tmp_path / "memory.sqlite3"
    _seeded_memory(path).close()

    ids = fact_seed_ids(path)

    store = SQLite(path, read_only=True)
    try:
        facts = store.recent(limit=10, types=("fact",))
    finally:
        store.close()
    continuity_ids = {
        node.id
        for node in facts
        if node.topic is not None
        and node.topic.name in ("session_scene", "session_summary")
    }
    assert len(ids) == 3
    assert continuity_ids
    assert set(ids).isdisjoint(continuity_ids)


def test_fact_seed_ids_empty_when_not_migrated(tmp_path: Path):
    path = tmp_path / "memory.sqlite3"
    sqlite3.connect(path).close()

    assert fact_seed_ids(path) == []


def test_seed_batches_split_evenly():
    assert seed_batches(["a", "b", "c", "d", "e"], 2) == [
        ["a", "b"],
        ["c", "d"],
        ["e"],
    ]
    assert seed_batches(["a"], 4) == [["a"]]


def test_dry_run_does_not_call_the_model(tmp_path: Path):
    path = tmp_path / "memory.sqlite3"
    _seeded_memory(path).close()
    model = _FinishModel()

    reports = run_dream_init(path, model=model, batch=2, dry_run=True)

    assert reports == []
    assert model.calls == 0


def test_dream_init_runs_one_dream_per_seed_batch(tmp_path: Path):
    path = tmp_path / "memory.sqlite3"
    _seeded_memory(path).close()
    model = _FinishModel()

    reports = run_dream_init(path, model=model, batch=2)

    assert len(reports) == 2
    assert model.calls == 2
    assert all(report["stop_reason"] == "done" for report in reports)
    assert reports[0]["created_associations"] == []


def test_build_dream_model_siliconflow_uses_env_key(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")

    model = build_dream_model("siliconflow")

    assert isinstance(model, ChatDreamModel)
    assert model.model == "deepseek-ai/DeepSeek-V4.1-Flash"
