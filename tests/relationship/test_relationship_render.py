"""Acceptance tests for issue #31: runtime integration + persona boundary.

Covers RELATIONSHIP.md §12 (runtime flow / model independence), §13 (persona
boundary), §1 (no default partner), and §15 acceptance criteria. Tests import
only relationship modules; the companion runtime pulls in ollama/TTS and is not
imported here.
"""

from __future__ import annotations

import copy
import re
from datetime import UTC, datetime

import pytest

from nacremancer.relationship import Relationship
from nacremancer.relationship.render import (
    ensure_identity,
    ensure_record_after_interaction,
    inject_relationship_context,
    relationship_context,
    relationship_context_header,
    render_relationship_context,
    run_session_boundary,
)

OWNER = "subj_agent"
TARGET = "subj_user"
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
EVIDENCE = {"e1", "e2"}

# Words that would imply a pre-existing romantic bond (§1, §13).
ROMANTIC_ASSUMPTIONS = ("girlfriend", "boyfriend", "partner", "lover", "spouse")


def _clock() -> datetime:
    return NOW


@pytest.fixture
def world(tmp_path):
    path = tmp_path / "persons"
    with Relationship(path, clock=_clock, evidence_exists=EVIDENCE.__contains__) as rel:
        yield rel


def _friend_with_affinity(rel: Relationship):
    """Subjects + record + a friend (active) with only affinity known."""
    ensure_identity(rel, owner_id=OWNER, target_id=TARGET)
    record = ensure_record_after_interaction(rel, owner_id=OWNER, target_id=TARGET)
    rel.apply_proposal(
        TARGET,
        {
            "dimension_updates": {
                "affinity": {
                    "value": 0.4,
                    "confidence": 0.7,
                    "evidence_ids": ["e1"],
                }
            },
            "relationship_assessments": [
                {
                    "type_id": "friend",
                    "status": "active",
                    "basis": "behavioral_inference",
                    "confidence": 0.8,
                    "evidence_ids": ["e1"],
                }
            ],
            "evidence_ids": ["e1"],
        },
        owner_id=OWNER,
    )
    return record


# -- 1. no record assumes nothing romantic ----------------------------------


def test_no_record_context_has_no_romantic_assumption():
    text = render_relationship_context(None)
    lowered = text.lower()
    for word in ROMANTIC_ASSUMPTIONS:
        assert word not in lowered
    assert "no relationship" in lowered


# -- 2. a fresh user gets the conservative text -----------------------------


def test_fresh_user_context_is_conservative(world):
    text = relationship_context(world, target_id=TARGET, owner_id=OWNER)
    lowered = text.lower()

    for word in ROMANTIC_ASSUMPTIONS:
        assert word not in lowered
    # No fabricated dimensions.
    assert "affinity" not in lowered
    assert "trust" not in lowered
    assert world.list_records() == []


# -- 3. known record renders only known facts -------------------------------


def test_known_record_renders_only_known_facts(world):
    _friend_with_affinity(world)

    text = relationship_context(world, target_id=TARGET, owner_id=OWNER)

    assert "friend (active)" in text
    assert "affinity" in text
    assert "0.4" in text

    # Unknown dimensions must not be fabricated as a value.
    for dimension in ("trust", "familiarity", "comfort"):
        assert not re.search(rf"\b{dimension}\b[^\n]*\b0(?:\.0+)?\b", text)

    lowered = text.lower()
    for word in ("girlfriend", "boyfriend", "lover", "spouse", "partner"):
        assert word not in lowered


# -- 4. unknown dimensions never render as zero -----------------------------


def test_unknown_dimensions_never_render_as_zero(world):
    _friend_with_affinity(world)

    text = relationship_context(world, target_id=TARGET, owner_id=OWNER)

    for dimension in ("trust", "familiarity", "comfort"):
        assert f"{dimension} 0" not in text
        assert f"{dimension}: 0" not in text
        assert f"{dimension}=0" not in text
        assert f"{dimension} 0.0" not in text
        # The dimension may only appear in the explicit unknown list.
        for line in text.splitlines():
            if re.search(rf"\b{dimension}\b", line):
                assert "unknown" in line.lower()


# -- 5. injection does not mutate and does not duplicate --------------------


def test_inject_relationship_context_is_pure_and_idempotent():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "how are you"},
    ]
    original = copy.deepcopy(messages)
    context = "No relationship has formed yet."

    first = inject_relationship_context(messages, context)

    assert messages == original  # input untouched
    assert first is not messages
    assert len(first) == len(original)  # no message added
    # fused into the assistant turn before the current user turn
    assert context in first[1]["content"]
    assert first[2] == original[2]  # user speech untouched
    assert [m["role"] for m in first] == ["user", "assistant", "user"]

    second = inject_relationship_context(first, context)

    assert len(second) == len(first)
    assert sum(1 for m in second if context in m["content"]) == 1
    assert second == first


def test_inject_preserves_role_alternation_in_all_shapes():
    cases = [
        [{"role": "user", "content": "seed"}],
        [
            {"role": "user", "content": "seed"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "next"},
        ],
        [{"role": "assistant", "content": "only assistant"}],
    ]
    for messages in cases:
        out = inject_relationship_context(messages, "ctx")
        roles = [m["role"] for m in out]
        # No two consecutive messages share a role.
        assert all(a != b for a, b in zip(roles, roles[1:])), (messages, out)
        assert len(out) == len(messages)


def test_inject_never_touches_the_seed_without_an_assistant_slot():
    # KnownPitfalls #1/#3: mutating messages[0] defeats the prefix cache.
    seed_only = [{"role": "user", "content": "seed"}]
    assert inject_relationship_context(seed_only, "ctx") == seed_only

    seed_plus_user = [
        {"role": "user", "content": "seed"},
        {"role": "user", "content": "next"},
    ]
    assert inject_relationship_context(seed_plus_user, "ctx") == seed_plus_user


def test_inject_uses_latest_assistant_carrier():
    # A change in the *first* assistant turn invalidates every token after it
    # (full re-prefill, measured 1.7s -> 17.4s at 3.6k tokens). The latest
    # assistant is already rewritten every turn by recall, so the block rides
    # there and only the tail is re-prefilled.
    messages = [
        {"role": "user", "content": "seed"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
    ]
    out = inject_relationship_context(messages, "ctx")

    assert len(out) == len(messages)
    assert "ctx" in out[3]["content"]  # latest assistant, right before "u2"
    assert "ctx" not in out[1]["content"]  # not the earliest assistant
    assert out[0]["content"] == "seed"  # seed untouched
    assert out[-1]["content"] == "u2"  # user speech untouched


def test_inject_uses_compact_header():
    out = inject_relationship_context(
        [
            {"role": "user", "content": "seed"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "next"},
        ],
        "ctx",
    )
    assert relationship_context_header() in out[1]["content"]


# -- 6. boundary hook fires exactly once, with no per-message path ----------


class _BoundarySpy:
    def __init__(self) -> None:
        self.boundary_calls = 0
        self.targets = None
        self.kwargs = None

    def on_session_boundary(self, target_ids, **kwargs):
        self.boundary_calls += 1
        self.targets = target_ids
        self.kwargs = kwargs
        return ["applied"]

    def get_record(self, target_id, owner_id=None):
        return None


def test_run_session_boundary_fires_once_and_not_per_message():
    spy = _BoundarySpy()

    # Per-turn helpers must never touch the boundary hook.
    render_relationship_context(None)
    relationship_context(spy, target_id=TARGET)
    inject_relationship_context([{"role": "user", "content": "hi"}], "ctx")
    assert spy.boundary_calls == 0

    result = run_session_boundary(spy, [TARGET], owner_id=OWNER, interacted=True)

    assert result == ["applied"]
    assert spy.boundary_calls == 1
    assert spy.targets == [TARGET]
    assert spy.kwargs is not None
    assert spy.kwargs["owner_id"] == OWNER
    assert spy.kwargs["interacted"] is True


def test_no_per_message_update_entry_point():
    import nacremancer.relationship.render as render_module

    for absent in (
        "on_message",
        "per_message",
        "record_interaction",
        "update_relationship",
    ):
        assert not hasattr(render_module, absent)


# -- 7. record creation is idempotent ---------------------------------------


def test_ensure_record_after_interaction_is_idempotent(world):
    ensure_identity(world, owner_id=OWNER, target_id=TARGET)

    first = ensure_record_after_interaction(world, owner_id=OWNER, target_id=TARGET)
    second = ensure_record_after_interaction(world, owner_id=OWNER, target_id=TARGET)

    assert first.id == second.id
    assert len(world.list_records()) == 1


def test_ensure_identity_creates_subjects_only(world):
    ensure_identity(world, owner_id=OWNER, target_id=TARGET)
    ensure_identity(world, owner_id=OWNER, target_id=TARGET)

    assert world.get_subject(OWNER) is not None
    assert world.get_subject(TARGET) is not None
    assert world.list_records() == []


# -- 8. rendering never creates a record ------------------------------------


def test_relationship_context_never_creates_record(world):
    ensure_identity(world, owner_id=OWNER, target_id=TARGET)

    text = relationship_context(world, target_id=TARGET, owner_id=OWNER)

    assert "no relationship" in text.lower()
    assert world.list_records() == []
    assert world.get_record(TARGET, owner_id=OWNER) is None


def test_relationship_context_unknown_target_creates_nothing(world):
    text = relationship_context(world, target_id="ghost")

    assert "no relationship" in text.lower()
    assert world.list_records() == []


# -- 9. unknown attitude is not asserted as verified ------------------------


def test_unknown_attitude_is_reported_as_unknown(world):
    ensure_identity(world, owner_id=OWNER, target_id=TARGET)
    ensure_record_after_interaction(world, owner_id=OWNER, target_id=TARGET)

    text = relationship_context(world, target_id=TARGET, owner_id=OWNER)

    attitude_lines = [line for line in text.splitlines() if "regards Nova" in line]
    assert len(attitude_lines) == 1
    attitude_line = attitude_lines[0].lower()
    assert "unknown" in attitude_line
    for feeling in ("positive", "negative", "neutral", "uncertain"):
        assert feeling not in attitude_line

    assert "not the target's confirmed state" in text.lower()
