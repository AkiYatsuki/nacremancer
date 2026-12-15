"""Tests for #56: Exploration (Association, Hypothesis, Open Question)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from brain.memory import Memory
from brain.memory.dreaming import (
    DEFAULT_EXPLORATION_TEMPERATURE,
    Dreaming,
    DreamingProposalError,
    DreamingStore,
    ExperienceQueue,
    ReflectionBudget,
    parse_exploration_proposal,
)

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _clock():
    return FIXED_NOW


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _FakeChat:
    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected extra model call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return _Response(response)


def _knowledge(*items) -> str:
    return json.dumps({"knowledge": list(items)}, ensure_ascii=False)


def _exploration(
    associations=(),
    hypotheses=(),
    open_questions=(),
    **extra,
) -> str:
    payload = {
        "associations": list(associations),
        "hypotheses": list(hypotheses),
        "open_questions": list(open_questions),
    }
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _verification(
    decision: str = "keep",
    confidence: float = 0.3,
    supporting_evidence_ids=(),
    related_memory_ids=(),
    **extra,
) -> str:
    payload = {
        "decision": decision,
        "confidence": confidence,
        "supporting_evidence_ids": list(supporting_evidence_ids),
        "contradicting_evidence_ids": [],
        "related_memory_ids": list(related_memory_ids),
        "continue_reflection": False,
    }
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _one_round() -> ReflectionBudget:
    return ReflectionBudget(min_rounds=1, max_rounds=1)


def _rows(path, sql, params=()):
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def _seed_two_memories(memory: Memory) -> tuple[str, str]:
    first = memory.remember("User likes jazz.", topic="music")
    second = memory.remember("User plays piano on weekends.", topic="music")
    return first, second


def test_exploration_generates_and_persists_all_three_types_with_provenance(
    tmp_path,
):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory_one, memory_two = _seed_two_memories(memory)
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User listened to a piano trio with a jazz drummer.",
                importance=2.0,
                source_id="src-1",
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    associations=[
                        {
                            "source_memory_id": memory_one,
                            "target_memory_id": memory_two,
                            "description": "Jazz listening and weekend piano may be linked.",
                            "confidence": 0.4,
                            "evidence_event_ids": [event.id],
                            "topic": "music",
                        }
                    ],
                    hypotheses=[
                        {
                            "statement": "User may enjoy ensemble jazz more than solo piano.",
                            "confidence": 0.35,
                            "supporting_evidence_ids": [event.id],
                            "contradicting_evidence_ids": [],
                            "related_memory_ids": [memory_one],
                            "topic": "music",
                        }
                    ],
                    open_questions=[
                        {
                            "question": "Does the user play jazz or classical piano?",
                            "related_memory_ids": [memory_two],
                            "related_evidence_ids": [event.id],
                            "current_hypothesis": "Possibly jazz given the trio.",
                            "topic": "music",
                        }
                    ],
                ),
                _verification(
                    confidence=0.35,
                    supporting_evidence_ids=[event.id],
                    related_memory_ids=[memory_one],
                ),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                exploration_model="exploration-model",
                exploration_temperature=0.8,
                exploration_max_tokens=700,
                reflection_budget=_one_round(),
            ) as dreaming:
                result = dreaming.run_once(run_id="run-exp")

                assert result.status == "completed"
                assert result.memory_ids == ()
                assert len(result.association_ids) == 1
                assert len(result.hypothesis_ids) == 1
                assert len(result.open_question_ids) == 1

                run = dreaming.get_run("run-exp")
                config = run["model_config"]
                assert config["temperature"] <= 0.2
                assert config["exploration_temperature"] == 0.8
                assert config["exploration_model"] == "exploration-model"
                assert config["exploration_max_tokens"] == 700

                # Separate model task: consolidation is conservative, exploration
                # is more divergent and sees snapshot ids.
                assert len(chat.calls) == 3
                consolidation, exploration, verification = chat.calls
                assert exploration["format"] == "json"
                assert (
                    exploration["options"]["temperature"]
                    > consolidation["options"]["temperature"]
                )
                assert exploration["model"] == "exploration-model"
                assert exploration["options"]["num_predict"] == 700
                prompt = exploration["messages"][0]["content"]
                assert memory_one in prompt
                assert memory_two in prompt
                assert event.id in prompt
                assert verification["options"]["temperature"] <= 0.2
                assert len(result.verification_round_ids) == 1

                with DreamingStore(path, clock=_clock) as store:
                    associations = store.associations_for_run("run-exp")
                    hypotheses = store.hypotheses_for_run("run-exp")
                    questions = store.open_questions_for_run("run-exp")

                assert len(associations) == 1
                association = associations[0]
                assert association.id == result.association_ids[0]
                assert association.dreaming_run_id == "run-exp"
                assert association.source_memory_id == memory_one
                assert association.target_memory_id == memory_two
                assert association.memory_ids == (memory_one, memory_two)
                assert association.evidence_event_ids == (event.id,)
                assert association.confidence == 0.4
                assert association.status == "proposed"

                assert len(hypotheses) == 1
                hypothesis = hypotheses[0]
                assert hypothesis.id == result.hypothesis_ids[0]
                assert hypothesis.statement == (
                    "User may enjoy ensemble jazz more than solo piano."
                )
                assert hypothesis.supporting_evidence_ids == (event.id,)
                assert hypothesis.contradicting_evidence_ids == ()
                assert hypothesis.related_memory_ids == (memory_one,)
                assert hypothesis.confidence == 0.35
                assert hypothesis.status == "proposed"

                assert len(questions) == 1
                question = questions[0]
                assert question.id == result.open_question_ids[0]
                assert question.question == (
                    "Does the user play jazz or classical piano?"
                )
                assert question.related_memory_ids == (memory_two,)
                assert question.related_evidence_ids == (event.id,)
                assert question.current_hypothesis == ("Possibly jazz given the trio.")
                assert question.status == "open"

                # Persisted JSON provenance columns round-trip.
                row = _rows(
                    path,
                    "SELECT memory_ids, evidence_event_ids FROM associations "
                    "WHERE id = ?",
                    (association.id,),
                )[0]
                assert json.loads(row["memory_ids"]) == [memory_one, memory_two]
                assert json.loads(row["evidence_event_ids"]) == [event.id]
    finally:
        memory.close()


def test_exploration_never_promotes_to_knowledge_or_mutates_memories(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory_one, memory_two = _seed_two_memories(memory)
        before = [
            dict(row)
            for row in _rows(
                path,
                "SELECT id, content, type, version FROM memory_entries ORDER BY id",
            )
        ]
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User mentioned a jazz concert.",
                importance=2.0,
                source_id="src-1",
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    associations=[
                        {
                            "source_memory_id": memory_one,
                            "target_memory_id": memory_two,
                            "description": "Both relate to music.",
                            "confidence": 0.9,
                            "status": "verified",
                        }
                    ],
                    hypotheses=[
                        {
                            "statement": "User is a professional pianist.",
                            "confidence": 0.99,
                            "type": "knowledge",
                            "status": "confirmed",
                            "supporting_evidence_ids": [event.id],
                        }
                    ],
                    open_questions=[
                        {
                            "question": "Which concert was it?",
                            "related_evidence_ids": [event.id],
                            "status": "resolved",
                        }
                    ],
                    # Exploration must never smuggle items into Knowledge.
                    knowledge=[
                        {
                            "content": "User is a professional pianist.",
                            "evidence_event_ids": [event.id],
                        }
                    ],
                ),
                _verification(confidence=0.3, supporting_evidence_ids=[event.id]),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=_one_round(),
            ) as dreaming:
                result = dreaming.run_once(run_id="run-isolation")

            assert result.memory_ids == ()
            assert len(result.association_ids) == 1
            assert len(result.hypothesis_ids) == 1
            assert len(result.open_question_ids) == 1

        after = [
            dict(row)
            for row in _rows(
                path,
                "SELECT id, content, type, version FROM memory_entries ORDER BY id",
            )
        ]
        assert after == before
        assert memory.recall("pianist") == []
        assert _rows(path, "SELECT id FROM evidence") == []
        assert _rows(path, "SELECT id FROM memory_versions") == []

        with DreamingStore(path, clock=_clock) as store:
            hypothesis = store.hypotheses_for_run("run-isolation")[0]
            association = store.associations_for_run("run-isolation")[0]
            question = store.open_questions_for_run("run-isolation")[0]
        assert hypothesis.status == "proposed"
        assert association.status == "proposed"
        assert question.status == "open"
        assert (
            _rows(path, "SELECT COUNT(*) FROM memory_entries WHERE type = 'knowledge'")[
                0
            ][0]
            == 0
        )
    finally:
        memory.close()


def test_structural_validation_drops_invalid_and_untraceable_items(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory_one, memory_two = _seed_two_memories(memory)
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User bought a record player.",
                importance=2.0,
                source_id="src-1",
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    associations=[
                        "not an object",
                        {
                            "source_memory_id": memory_one,
                            "target_memory_id": "invented-memory",
                            "description": "Bad target.",
                        },
                        {
                            "source_memory_id": memory_one,
                            "target_memory_id": memory_one,
                            "description": "Self link.",
                        },
                        {
                            "source_memory_id": memory_one,
                            "target_memory_id": memory_two,
                            "description": "Valid link.",
                            "confidence": 5,
                            "evidence_event_ids": [event.id, "invented-event"],
                        },
                        {
                            "source_memory_id": memory_two,
                            "target_memory_id": memory_one,
                            "description": "Valid link.",
                        },
                    ],
                    hypotheses=[
                        {
                            "statement": "",
                            "supporting_evidence_ids": [event.id],
                        },
                        {
                            "statement": "Untraceable guess.",
                            "supporting_evidence_ids": ["invented-event"],
                        },
                        {
                            "statement": "Record player may revive a vinyl hobby.",
                            "confidence": "not-a-number",
                            "supporting_evidence_ids": [event.id, "invented-event"],
                            "contradicting_evidence_ids": ["invented-event"],
                            "related_memory_ids": ["invented-memory"],
                            "status": "confirmed",
                        },
                    ],
                    open_questions=[
                        {
                            "question": "No provenance question.",
                            "related_evidence_ids": ["invented-event"],
                        },
                        {
                            "question": "What genres will they collect?",
                            "related_memory_ids": [memory_one, "invented-memory"],
                            "related_evidence_ids": ["invented-event"],
                        },
                    ],
                ),
                _verification(confidence=0.5, supporting_evidence_ids=[event.id]),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=_one_round(),
            ) as dreaming:
                result = dreaming.run_once(run_id="run-validate")

        with DreamingStore(path, clock=_clock) as store:
            associations = store.associations_for_run("run-validate")
            hypotheses = store.hypotheses_for_run("run-validate")
            questions = store.open_questions_for_run("run-validate")

        # Association: invalid/self/duplicate items dropped; valid one capped.
        assert len(associations) == 1
        assert associations[0].description == "Valid link."
        assert associations[0].confidence == 1.0
        assert associations[0].evidence_event_ids == (event.id,)
        assert associations[0].memory_ids == (memory_one, memory_two)

        # Hypothesis: empty/untraceable dropped; invalid ids filtered and the
        # model's claimed "confirmed" status is never trusted.
        assert len(hypotheses) == 1
        hypothesis = hypotheses[0]
        assert hypothesis.statement == ("Record player may revive a vinyl hobby.")
        assert hypothesis.confidence == 0.3
        assert hypothesis.supporting_evidence_ids == (event.id,)
        assert hypothesis.contradicting_evidence_ids == ()
        assert hypothesis.related_memory_ids == ()
        assert hypothesis.status == "proposed"

        assert len(questions) == 1
        assert questions[0].question == "What genres will they collect?"
        assert questions[0].related_memory_ids == (memory_one,)
        assert questions[0].related_evidence_ids == ()
        assert result.association_ids == tuple(a.id for a in associations)
    finally:
        memory.close()


@pytest.mark.parametrize(
    "bad_exploration",
    [
        "not json at all",
        json.dumps({"associations": {"not": "a list"}}),
        json.dumps({"hypotheses": "wrong"}),
        json.dumps({"open_questions": 3}),
    ],
)
def test_invalid_exploration_structure_fails_run_and_rolls_back(
    tmp_path, bad_exploration
):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User adopted a cat.", importance=2.0, source_id="src-1"
            )
            chat = _FakeChat(
                _knowledge(
                    {
                        "content": "User adopted a cat.",
                        "evidence_event_ids": [event.id],
                    }
                ),
                bad_exploration,
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                with pytest.raises(DreamingProposalError):
                    dreaming.run_once(run_id="run-bad-exp")

                assert dreaming.get_run("run-bad-exp")["status"] == "failed"
                assert queue.checkpoint() == 0
                assert queue.pending(since_checkpoint=0) == [event]

        # Knowledge produced by the same run is rolled back too: the run is a
        # single transaction, nothing partial is visible.
        assert _rows(path, "SELECT id FROM memory_entries") == []
        assert _rows(path, "SELECT id FROM evidence") == []
        assert _rows(path, "SELECT id FROM associations") == []
        assert _rows(path, "SELECT id FROM hypotheses") == []
        assert _rows(path, "SELECT id FROM open_questions") == []
    finally:
        memory.close()


@pytest.mark.parametrize(
    "empty_exploration",
    [
        json.dumps({"associations": [], "hypotheses": [], "open_questions": []}),
        "{}",
        json.dumps({"associations": []}),
    ],
)
def test_empty_findings_is_valid_and_completes(tmp_path, empty_exploration):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue("User drank tea.", importance=2.0, source_id="src-1")
            chat = _FakeChat(
                _knowledge(
                    {
                        "content": "User drank tea.",
                        "evidence_event_ids": [event.id],
                    }
                ),
                empty_exploration,
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-empty-exp")

            assert result.status == "completed"
            assert len(result.memory_ids) == 1
            assert result.association_ids == ()
            assert result.hypothesis_ids == ()
            assert result.open_question_ids == ()
            assert queue.checkpoint() == event.seq
    finally:
        memory.close()


def test_no_events_skips_exploration_model_and_writes_nothing(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        _seed_two_memories(memory)
        chat = _FakeChat()
        with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
            result = dreaming.run_once(run_id="run-no-events")
        assert result.status == "completed"
        assert chat.calls == []
        assert _rows(path, "SELECT id FROM associations") == []
        assert _rows(path, "SELECT id FROM hypotheses") == []
        assert _rows(path, "SELECT id FROM open_questions") == []
    finally:
        memory.close()


def test_exploration_retry_and_repeat_run_are_idempotent_and_scoped(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory_one, memory_two = _seed_two_memories(memory)

        def exploration_output(event_id: str, label: str) -> str:
            return _exploration(
                associations=[
                    {
                        "source_memory_id": memory_one,
                        "target_memory_id": memory_two,
                        "description": f"Link {label}.",
                        "evidence_event_ids": [event_id],
                    }
                ],
                hypotheses=[
                    {
                        "statement": f"Hypothesis {label}.",
                        "supporting_evidence_ids": [event_id],
                    }
                ],
                open_questions=[
                    {
                        "question": f"Question {label}?",
                        "related_evidence_ids": [event_id],
                    }
                ],
            )

        with ExperienceQueue(memory) as queue:
            first = queue.enqueue(
                "User played a jazz record.", importance=2.0, source_id="src-1"
            )
            knowledge_first = _knowledge()

            def verification_output(event_id: str) -> str:
                return _verification(
                    confidence=0.3,
                    supporting_evidence_ids=[event_id],
                )

            chat = _FakeChat(
                knowledge_first,
                exploration_output(first.id, "one"),
                verification_output(first.id),
                knowledge_first,
                exploration_output(first.id, "one"),
                verification_output(first.id),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=_one_round(),
            ) as dreaming:
                with patch.object(
                    DreamingStore,
                    "insert_exploration_in_txn",
                    side_effect=RuntimeError("commit failed"),
                ):
                    with pytest.raises(RuntimeError, match="commit failed"):
                        dreaming.run_once(run_id="run-repeat")

                assert _rows(path, "SELECT id FROM associations") == []
                assert _rows(path, "SELECT id FROM hypotheses") == []
                assert _rows(path, "SELECT id FROM open_questions") == []
                assert dreaming.get_run("run-repeat")["status"] == "failed"

                # Retrying the same run_id uses the same frozen snapshot and
                # persists each exploration object exactly once.
                result = dreaming.run_once(run_id="run-repeat")
                assert result.status == "completed"
                assert len(result.association_ids) == 1
                assert len(result.hypothesis_ids) == 1
                assert len(result.open_question_ids) == 1
                assert len(chat.calls) == 6

                calls_before = len(chat.calls)
                again = dreaming.run_once(run_id="run-repeat")
                assert again == result
                assert len(chat.calls) == calls_before
                assert [
                    tuple(row) for row in _rows(path, "SELECT id FROM associations")
                ] == [(result.association_ids[0],)]

                # A later run gets its own objects and keeps the old rows.
                second = queue.enqueue(
                    "User bought another jazz record.",
                    importance=2.0,
                    source_id="src-2",
                )
                chat.responses.extend(
                    [
                        knowledge_first,
                        exploration_output(second.id, "two"),
                        verification_output(second.id),
                    ]
                )
                second_result = dreaming.run_once(run_id="run-second")
                assert second_result.association_ids != result.association_ids
                with DreamingStore(path, clock=_clock) as store:
                    assert len(store.associations_for_run("run-repeat")) == 1
                    assert len(store.associations_for_run("run-second")) == 1
                    assert len(store.hypotheses_for_run("run-repeat")) == 1
                    assert len(store.hypotheses_for_run("run-second")) == 1
                    assert len(store.open_questions_for_run("run-repeat")) == 1
                    assert len(store.open_questions_for_run("run-second")) == 1

        assert len(_rows(path, "SELECT id FROM associations")) == 2
        assert len(_rows(path, "SELECT id FROM hypotheses")) == 2
        assert len(_rows(path, "SELECT id FROM open_questions")) == 2
    finally:
        memory.close()


def test_prose_may_reference_real_ids_and_validator_rejects_bad_ids():
    valid_memory_ids = ["mem_001", "mem_002", "abcdef1234567890"]
    valid_event_ids = ["event_002", "1234567890abcdef"]
    raw = json.dumps(
        {
            "associations": [
                {
                    "source_memory_id": "mem_001",
                    "target_memory_id": "mem_002",
                    "description": "mem_001 and mem_002 both mention phone anxiety.",
                },
                {
                    "source_memory_id": "mem_001",
                    "target_memory_id": "mem_002",
                    "description": "Missing mem_999 reference.",
                },
                {
                    "source_memory_id": "mem_001",
                    "target_memory_id": "mem_002",
                    "description": "Truncated abcdef12 reference.",
                },
                {
                    "source_memory_id": "mem_001",
                    "target_memory_id": "mem_002",
                    "description": "Short abcdef reference.",
                },
                {
                    "source_memory_id": "mem_001",
                    "target_memory_id": "mem_002",
                    "description": ("abcdef1234567890 relates to 1234567890abcdef."),
                },
            ],
            "hypotheses": [
                {
                    "statement": "event_002 and mem_001 suggest a pattern.",
                    "supporting_evidence_ids": ["event_002"],
                },
                {
                    "statement": "memory_id=event_002 shows dislike.",
                    "supporting_evidence_ids": ["event_002"],
                },
                {
                    "statement": "event_id=mem_001 was mentioned.",
                    "related_memory_ids": ["mem_001"],
                },
                {
                    "statement": "Mentions MEM_001 with wrong case.",
                    "related_memory_ids": ["mem_001"],
                },
            ],
            "open_questions": [
                {
                    "question": "How do mem_001 and event_002 relate?",
                    "related_memory_ids": ["mem_001"],
                    "related_evidence_ids": ["event_002"],
                    "current_hypothesis": "mem_001 may explain event_002.",
                },
                {
                    "question": "What about mem_999?",
                    "related_memory_ids": ["mem_001"],
                },
                {
                    "question": "How does mem_001 relate?",
                    "related_memory_ids": ["mem_001"],
                    "current_hypothesis": "memory_id=event_002 is relevant.",
                },
            ],
        }
    )
    proposal = parse_exploration_proposal(
        raw,
        valid_memory_ids=valid_memory_ids,
        valid_event_ids=valid_event_ids,
    )

    assert len(proposal.associations) == 2
    assert proposal.associations[0].description == (
        "mem_001 and mem_002 both mention phone anxiety."
    )
    assert proposal.associations[1].description == (
        "abcdef1234567890 relates to 1234567890abcdef."
    )
    assert len(proposal.hypotheses) == 1
    assert proposal.hypotheses[0].statement == (
        "event_002 and mem_001 suggest a pattern."
    )
    assert len(proposal.open_questions) == 1
    assert proposal.open_questions[0].question == (
        "How do mem_001 and event_002 relate?"
    )
    assert proposal.open_questions[0].current_hypothesis == (
        "mem_001 may explain event_002."
    )


def test_dreaming_keeps_prose_memory_id_references_when_real(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory_one, memory_two = _seed_two_memories(memory)
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User mentioned a phone call to a Kyoto clinic.",
                importance=2.0,
                source_id="src-1",
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    associations=[
                        {
                            "source_memory_id": memory_one,
                            "target_memory_id": memory_two,
                            "description": (
                                f"{memory_one} and {memory_two} both relate to music."
                            ),
                        }
                    ],
                    hypotheses=[
                        {
                            "statement": (
                                f"{memory_one} may influence {event.id} "
                                "in the phone-call context."
                            ),
                            "supporting_evidence_ids": [event.id],
                        }
                    ],
                    open_questions=[
                        {
                            "question": f"How does {memory_one} explain {event.id}?",
                            "related_memory_ids": [memory_one],
                            "related_evidence_ids": [event.id],
                        }
                    ],
                ),
                _verification(confidence=0.3, supporting_evidence_ids=[event.id]),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=_one_round(),
            ) as dreaming:
                result = dreaming.run_once(run_id="run-prose-ids")

            assert len(result.association_ids) == 1
            assert len(result.hypothesis_ids) == 1
            assert len(result.open_question_ids) == 1
            with DreamingStore(path, clock=_clock) as store:
                association = store.associations_for_run("run-prose-ids")[0]
                hypothesis = store.hypotheses_for_run("run-prose-ids")[0]
                question = store.open_questions_for_run("run-prose-ids")[0]
            assert memory_one in association.description
            assert memory_two in association.description
            assert event.id in hypothesis.statement
            assert memory_one in question.question
            assert event.id in question.question
    finally:
        memory.close()


def test_exploration_temperature_default_is_frozen_at_0_7():
    assert DEFAULT_EXPLORATION_TEMPERATURE == 0.7
    import inspect

    default = (
        inspect.signature(Dreaming.__init__)
        .parameters["exploration_temperature"]
        .default
    )
    assert default == 0.7


def test_migration_creates_exploration_tables(tmp_path):
    path = tmp_path / "memory.sqlite3"
    with Memory(path):
        pass
    tables = {
        row[0]
        for row in _rows(
            path,
            "SELECT name FROM sqlite_master WHERE type = 'table'",
        )
    }
    assert {"associations", "hypotheses", "open_questions"} <= tables
    with sqlite3.connect(path) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    assert version == 12
