"""Dreaming person-node actions: create/update only the affected profile."""

from __future__ import annotations

from nacremancer.memory import SQLite, execute_action
from nacremancer.person_profile import PersonProfileStore


def test_dream_actions_create_and_update_person_profile(tmp_path):
    store = SQLite(tmp_path / "memory.sqlite3")
    persons = tmp_path / "persons"
    try:
        created = execute_action(
            store,
            {
                "action": "create_person",
                "arguments": {"person_id": "subj_user", "subject_kind": "human"},
            },
            persons_dir=persons,
        )
        assert created.status == "success"
        assert created.result["created"] is True

        updated = execute_action(
            store,
            {
                "action": "update_person",
                "arguments": {
                    "person_id": "subj_user",
                    "section": "Understanding",
                    "content": "Values direct honesty.",
                },
            },
            persons_dir=persons,
        )
        assert updated.status == "success"
        assert updated.result["changed"] is True

        reloaded = PersonProfileStore(persons).load("subj_user")
        assert reloaded is not None
        assert reloaded.sections["Understanding"] == "Values direct honesty."

        missing = execute_action(
            store,
            {
                "action": "update_person",
                "arguments": {
                    "person_id": "subj_missing",
                    "section": "Understanding",
                    "content": "x",
                },
            },
            persons_dir=persons,
        )
        assert missing.status == "error"
    finally:
        store.close()
