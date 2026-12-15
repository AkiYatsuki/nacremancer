"""Tests for #57: verification, budgeted reflection and confidence rules."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

import pytest

from brain.memory import Memory
from brain.memory.dreaming import (
    Dreaming,
    DreamingStore,
    EvidenceProfile,
    ExperienceQueue,
    ReflectionBudget,
    compute_confidence,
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


def _knowledge() -> str:
    return json.dumps({"knowledge": []}, ensure_ascii=False)


def _exploration(hypotheses=(), open_questions=()) -> str:
    return json.dumps(
        {
            "associations": [],
            "hypotheses": list(hypotheses),
            "open_questions": list(open_questions),
        },
        ensure_ascii=False,
    )


def _verification(
    decision: str = "keep",
    confidence: float = 0.3,
    supporting=(),
    contradicting=(),
    related=(),
    statement=None,
    question=None,
    continue_reflection=False,
    prediction_validated=False,
    **extra,
) -> str:
    payload = {
        "decision": decision,
        "confidence": confidence,
        "supporting_evidence_ids": list(supporting),
        "contradicting_evidence_ids": list(contradicting),
        "related_memory_ids": list(related),
        "statement": statement,
        "question": question,
        "rationale": "evidence-based reflection",
        "continue_reflection": continue_reflection,
        "prediction_validated": prediction_validated,
    }
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _rows(path, sql, params=()):
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def _one_round() -> ReflectionBudget:
    return ReflectionBudget(min_rounds=1, max_rounds=1)


def test_verification_retrieves_support_and_counter_evidence_and_revises(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory_one = memory.remember("User talked about phone calls.", topic="phone")
        with ExperienceQueue(memory) as queue:
            support = queue.enqueue(
                "User called the clinic calmly and felt fine.",
                importance=2.0,
                source_id="src-support",
                timestamp="2026-01-01T09:00:00+00:00",
            )
            counter = queue.enqueue(
                "User avoided a phone call and felt anxious.",
                importance=2.0,
                source_id="src-counter",
                timestamp="2026-01-02T09:00:00+00:00",
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    hypotheses=[
                        {
                            "statement": "User is comfortable with phone calls.",
                            "confidence": 0.7,
                            "supporting_evidence_ids": [support.id],
                            "contradicting_evidence_ids": [],
                            "related_memory_ids": [memory_one],
                            "topic": "phone",
                        }
                    ]
                ),
                _verification(
                    decision="refute",
                    confidence=0.15,
                    supporting=[support.id],
                    contradicting=[counter.id],
                    related=[memory_one],
                    statement=(
                        "User may be comfortable with some phone calls but "
                        "avoids others."
                    ),
                ),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=_one_round(),
            ) as dreaming:
                result = dreaming.run_once(run_id="run-counter")

        assert result.status == "completed"
        assert len(result.verification_round_ids) == 1
        assert len(chat.calls) == 3
        verification_prompt = chat.calls[2]["messages"][0]["content"]
        assert support.id in verification_prompt
        assert counter.id in verification_prompt
        assert "User called the clinic calmly" in verification_prompt
        assert "User avoided a phone call" in verification_prompt
        assert "counter-evidence" in verification_prompt

        with DreamingStore(path, clock=_clock) as store:
            hypothesis = store.hypotheses_for_run("run-counter")[0]
            rounds = store.verification_rounds_for_run("run-counter")
        assert len(rounds) == 1
        round_ = rounds[0]
        assert round_.id == result.verification_round_ids[0]
        assert round_.decision == "refute"
        assert round_.statement == (
            "User may be comfortable with some phone calls but avoids others."
        )
        assert round_.supporting_evidence_ids == (support.id,)
        assert round_.contradicting_evidence_ids == (counter.id,)
        assert support.id in round_.retrieved_event_ids
        assert counter.id in round_.retrieved_event_ids
        assert round_.evidence_profile.has_counter_evidence is True
        assert round_.evidence_profile.counter_evidence_count == 1
        assert round_.evidence_profile.source_count == 1
        assert round_.confidence < 0.7
        assert round_.confidence <= 0.45

        assert hypothesis.status in {"weakened", "refuted"}
        assert hypothesis.statement == (
            "User may be comfortable with some phone calls but avoids others."
        )
        assert hypothesis.contradicting_evidence_ids == (counter.id,)
        assert hypothesis.confidence == round_.confidence
        # Verification never writes Knowledge or memories.
        assert _rows(path, "SELECT id FROM memory_entries WHERE type='knowledge'") == []
        assert result.memory_ids == ()
    finally:
        memory.close()


def test_repeated_rounds_without_new_evidence_do_not_inflate_confidence(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User called the clinic calmly.",
                importance=2.0,
                source_id="src-1",
            )
            verification_responses = [
                _verification(
                    decision="keep",
                    confidence=0.99,
                    supporting=[event.id],
                    continue_reflection=True,
                )
                for _ in range(5)
            ]
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    hypotheses=[
                        {
                            "statement": "User is comfortable with phone calls.",
                            "confidence": 0.5,
                            "supporting_evidence_ids": [event.id],
                        }
                    ]
                ),
                *verification_responses,
            )
            # Default budget: 3-5 rounds; model keeps asking to continue.
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-repeat-evidence")

        assert result.status == "completed"
        assert len(chat.calls) == 2 + 5
        with DreamingStore(path, clock=_clock) as store:
            rounds = store.verification_rounds_for_run("run-repeat-evidence")
            hypothesis = store.hypotheses_for_run("run-repeat-evidence")[0]
        assert len(rounds) == 5
        assert [item.round_index for item in rounds] == [0, 1, 2, 3, 4]
        first_confidence = rounds[0].confidence
        assert first_confidence <= 0.3
        assert all(item.confidence == first_confidence for item in rounds)
        assert hypothesis.confidence == first_confidence
        assert rounds[-1].evidence_profile.source_count == 1
    finally:
        memory.close()


def test_reflection_defaults_to_min_rounds_even_when_model_wants_to_stop(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User called the clinic.", importance=2.0, source_id="s1"
            )
            responses = [
                _verification(
                    decision="support",
                    confidence=0.6,
                    supporting=[event.id],
                    continue_reflection=False,
                )
                for _ in range(3)
            ]
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    hypotheses=[
                        {
                            "statement": "User is comfortable with phone calls.",
                            "confidence": 0.4,
                            "supporting_evidence_ids": [event.id],
                        }
                    ]
                ),
                *responses,
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-min")
        assert result.status == "completed"
        assert len(chat.calls) == 5
        with DreamingStore(path, clock=_clock) as store:
            rounds = store.verification_rounds_for_run("run-min")
        assert len(rounds) == 3
    finally:
        memory.close()


def test_confidence_rewards_multi_source_temporal_and_prediction_evidence(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            first = queue.enqueue(
                "User called the clinic calmly.",
                importance=2.0,
                source_id="src-1",
                timestamp="2026-01-01T09:00:00+00:00",
            )
            second = queue.enqueue(
                "User answered a phone call without anxiety.",
                importance=2.0,
                source_id="src-2",
                timestamp="2026-01-02T09:00:00+00:00",
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    hypotheses=[
                        {
                            "statement": "User is comfortable with phone calls.",
                            "confidence": 0.4,
                            "supporting_evidence_ids": [first.id],
                        }
                    ]
                ),
                _verification(
                    decision="support",
                    confidence=0.99,
                    supporting=[first.id, second.id],
                    prediction_validated=True,
                ),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=_one_round(),
            ) as dreaming:
                result = dreaming.run_once(run_id="run-multi")
        assert result.status == "completed"
        with DreamingStore(path, clock=_clock) as store:
            round_ = store.verification_rounds_for_run("run-multi")[0]
            hypothesis = store.hypotheses_for_run("run-multi")[0]
        profile = round_.evidence_profile
        assert profile.supporting_event_count == 2
        assert profile.source_count == 2
        assert profile.independent_sources == ("src-1", "src-2")
        assert profile.temporal_repetition is True
        assert len(profile.distinct_dates) == 2
        assert profile.prediction_validated is True
        assert profile.has_counter_evidence is False
        # Evidence-based score: 0.2 + 0.2 (events) + 0.1 (extra source)
        # + 0.1 (temporal) + 0.1 (prediction) = 0.7, capped by model 0.99.
        assert round_.confidence == pytest.approx(0.7)
        assert hypothesis.confidence == pytest.approx(0.7)
        assert hypothesis.status == "supported"
    finally:
        memory.close()


def test_budget_exhaustion_stops_early_and_opens_question(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User mentioned a phone call.", importance=2.0, source_id="s1"
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    hypotheses=[
                        {
                            "statement": "User avoids phone calls.",
                            "confidence": 0.5,
                            "supporting_evidence_ids": [event.id],
                        }
                    ]
                ),
                _verification(
                    decision="keep",
                    confidence=0.4,
                    supporting=[event.id],
                    continue_reflection=True,
                ),
                _verification(
                    decision="keep",
                    confidence=0.4,
                    supporting=[event.id],
                    continue_reflection=True,
                ),
            )
            budget = ReflectionBudget(min_rounds=3, max_rounds=5, max_calls=2)
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=budget,
            ) as dreaming:
                result = dreaming.run_once(run_id="run-budget")
        assert result.status == "completed"
        assert len(chat.calls) == 4  # consolidation + exploration + 2 calls
        with DreamingStore(path, clock=_clock) as store:
            rounds = store.verification_rounds_for_run("run-budget")
            hypothesis = store.hypotheses_for_run("run-budget")[0]
            questions = store.open_questions_for_run("run-budget")
        assert len(rounds) == 2
        assert hypothesis.status == "open_question"
        assert hypothesis.confidence <= 0.3
        assert len(questions) == 1
        assert "User avoids phone calls." in questions[0].question
        assert questions[0].status == "open"
        assert result.open_question_ids == (questions[0].id,)
        assert _rows(path, "SELECT id FROM memory_entries WHERE type='knowledge'") == []
    finally:
        memory.close()


def test_reflection_budget_limits_calls_prompt_completion_tokens_and_time():
    now = [100.0]
    budget = ReflectionBudget(
        max_calls=1,
        max_prompt_tokens=100,
        max_completion_tokens=100,
        max_seconds=10.0,
        clock=lambda: now[0],
    )
    assert budget.can_call(10, completion_tokens=10)
    budget.record_call(prompt_tokens=10, completion_tokens=10)
    assert not budget.can_call(10, completion_tokens=10)
    assert budget.exhausted_reason() == "max_calls"

    prompt_limited = ReflectionBudget(
        max_calls=10,
        max_prompt_tokens=5,
        max_completion_tokens=100,
        max_seconds=100.0,
        clock=lambda: 0.0,
    )
    assert not prompt_limited.can_call(6, completion_tokens=1)

    completion_limited = ReflectionBudget(
        max_calls=10,
        max_prompt_tokens=100,
        max_completion_tokens=5,
        max_seconds=100.0,
        clock=lambda: 0.0,
    )
    assert not completion_limited.can_call(1, completion_tokens=6)

    timed = ReflectionBudget(
        max_calls=10,
        max_prompt_tokens=100,
        max_completion_tokens=100,
        max_seconds=5.0,
        clock=lambda: now[0],
    )
    now[0] += 5.0
    assert not timed.can_call(1, completion_tokens=1)
    assert timed.exhausted_reason() == "max_seconds"


def test_unverifiable_hypothesis_becomes_open_question_not_knowledge(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User mentioned a phone call to a clinic.",
                importance=2.0,
                source_id="s1",
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    hypotheses=[
                        {
                            "statement": "User is anxious about all phone calls.",
                            "confidence": 0.6,
                            "supporting_evidence_ids": [event.id],
                        }
                    ]
                ),
                _verification(
                    decision="open_question",
                    confidence=0.2,
                    supporting=[event.id],
                    question="Does the user feel anxious about every phone call?",
                ),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=_one_round(),
            ) as dreaming:
                result = dreaming.run_once(run_id="run-open")
        assert result.status == "completed"
        assert result.memory_ids == ()
        with DreamingStore(path, clock=_clock) as store:
            hypothesis = store.hypotheses_for_run("run-open")[0]
            questions = store.open_questions_for_run("run-open")
        assert hypothesis.status == "open_question"
        assert hypothesis.confidence <= 0.3
        assert len(questions) == 1
        question = questions[0]
        assert question.question == "Does the user feel anxious about every phone call?"
        assert question.current_hypothesis == "User is anxious about all phone calls."
        assert question.related_evidence_ids == (event.id,)
        assert question.status == "open"
        assert result.open_question_ids == (question.id,)
        assert _rows(path, "SELECT id FROM memory_entries WHERE type='knowledge'") == []
        assert _rows(path, "SELECT id FROM evidence") == []
    finally:
        memory.close()


def test_revision_then_abandon_updates_statement_and_stops_reflection(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User postponed a phone call twice.",
                importance=2.0,
                source_id="s1",
            )
            chat = _FakeChat(
                _knowledge(),
                _exploration(
                    hypotheses=[
                        {
                            "statement": "User dislikes phone calls.",
                            "confidence": 0.6,
                            "supporting_evidence_ids": [event.id],
                        }
                    ]
                ),
                _verification(
                    decision="revise",
                    confidence=0.35,
                    supporting=[event.id],
                    statement="User may avoid phone calls when feeling pressured.",
                    continue_reflection=True,
                ),
                _verification(
                    decision="abandon",
                    confidence=0.1,
                    supporting=[event.id],
                    statement="User may avoid phone calls when feeling pressured.",
                    continue_reflection=True,
                ),
            )
            budget = ReflectionBudget(min_rounds=2, max_rounds=5)
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                reflection_budget=budget,
            ) as dreaming:
                result = dreaming.run_once(run_id="run-revise-abandon")
        assert result.status == "completed"
        assert len(chat.calls) == 4  # consolidation + exploration + 2 rounds
        second_prompt = chat.calls[3]["messages"][0]["content"]
        assert "User may avoid phone calls when feeling pressured." in second_prompt
        with DreamingStore(path, clock=_clock) as store:
            rounds = store.verification_rounds_for_run("run-revise-abandon")
            hypothesis = store.hypotheses_for_run("run-revise-abandon")[0]
            questions = store.open_questions_for_run("run-revise-abandon")
        assert [item.decision for item in rounds] == ["revise", "abandon"]
        assert rounds[0].statement == (
            "User may avoid phone calls when feeling pressured."
        )
        assert hypothesis.statement == (
            "User may avoid phone calls when feeling pressured."
        )
        assert hypothesis.status == "abandoned"
        assert hypothesis.confidence <= 0.1
        assert questions == []
    finally:
        memory.close()


def test_compute_confidence_penalizes_counter_evidence_and_caps_single_source():
    single_source = EvidenceProfile(
        source_count=1,
        independent_sources=("s1",),
        distinct_dates=("2026-01-01",),
        supporting_event_count=2,
    )
    single = compute_confidence(
        0.5,
        decision="support",
        model_confidence=0.99,
        profile=single_source,
    )
    assert single <= 0.5

    counter = EvidenceProfile(
        source_count=2,
        independent_sources=("s1", "s2"),
        distinct_dates=("2026-01-01", "2026-01-02"),
        temporal_repetition=True,
        counter_evidence_count=2,
        has_counter_evidence=True,
        supporting_event_count=2,
        prediction_validated=True,
    )
    lowered = compute_confidence(
        0.5,
        decision="refute",
        model_confidence=0.99,
        profile=counter,
    )
    assert lowered <= 0.45
    assert lowered <= 0.35
