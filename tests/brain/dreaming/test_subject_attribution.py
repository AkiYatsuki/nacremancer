"""Subject attribution tests for Dreaming (speaker/experiencer/actor/subject)."""

from __future__ import annotations

import json
import re

from brain. import Memory
from brain..dreaming import (
    Dreaming,
    DreamingStore,
    ExperienceQueue,
    ReflectionBudget,
)
from brain..dreaming.verification import OPEN_QUESTION_CONFIDENCE_CAP
from brain.system_one.notice import Context, MemoryState

_EVENT_ID_RE = re.compile(r"^- (?:event_)?id=([^\s|]+)", re.MULTILINE)


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _ScriptedChat:
    """Dispatch by phase so dropped items never desynchronize the script."""

    def __init__(
        self,
        *,
        knowledge,
        hypotheses=(),
        verification=None,
    ) -> None:
        self.knowledge = knowledge
        self.hypotheses = hypotheses
        self.verification = verification
        self.prompts: list[str] = []

    def __call__(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        self.prompts.append(prompt)
        if "You consolidate Ani's long-term memory" in prompt:
            payload = (
                self.knowledge(prompt) if callable(self.knowledge) else self.knowledge
            )
            content = json.dumps({"knowledge": list(payload)}, ensure_ascii=False)
        elif "You are exploring Ani's experiences" in prompt:
            hypotheses = (
                self.hypotheses(prompt)
                if callable(self.hypotheses)
                else self.hypotheses
            )
            content = json.dumps(
                {
                    "associations": [],
                    "hypotheses": list(hypotheses),
                    "open_questions": [],
                },
                ensure_ascii=False,
            )
        else:
            if self.verification is not None:
                payload = (
                    self.verification(prompt)
                    if callable(self.verification)
                    else self.verification
                )
            else:
                payload = {"decision": "abandon", "confidence": 0.1}
            content = json.dumps(payload, ensure_ascii=False)
        return _Response(content)


def _event_id_from_prompt(prompt: str) -> str:
    match = _EVENT_ID_RE.search(prompt)
    assert match is not None
    return match.group(1)


def _run(tmp_path, name, event, chat):
    path = tmp_path / f"{name}.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            queued = queue.enqueue(
                event["content"],
                importance=2.0,
                source_id="src-1",
                timestamp="2026-01-01T10:00:00+00:00",
                topic="identity",
                keywords=["identity"],
                **{
                    key: event[key]
                    for key in ("speaker", "experiencer", "actor", "subject")
                    if key in event
                },
            )
        with Dreaming(
            memory,
            chat_fn=chat,
            reflection_budget=ReflectionBudget(min_rounds=1, max_rounds=1),
        ) as dreaming:
            result = dreaming.run_once(run_id="run-subject")
        with DreamingStore(path) as store:
            knowledge = [
                item
                for item in store.memory_snapshot()
                if item.get("type") == "knowledge"
            ]
            hypotheses = store.hypotheses_for_run("run-subject")
            snapshot = store.get_run("run-subject")["snapshot"]
        return result, queued, knowledge, hypotheses, snapshot
    finally:
        memory.close()


def test_paired_ani_and_user_experiences_are_never_swapped(tmp_path):
    cases = [
        (
            "ani",
            "Ani experiences an emotional breakdown after learning she is a creation.",
            "ani",
            "user",
        ),
        (
            "user",
            "The user experiences an emotional breakdown after learning Ani is a creation.",
            "user",
            "ani",
        ),
    ]
    for name, content, expected, opposite in cases:
        event = {
            "content": content,
            "speaker": expected,
            "experiencer": expected,
            "actor": None,
            "subject": expected,
        }

        def knowledge(prompt, content=content, expected=expected):
            return [
                {
                    "content": content,
                    "evidence_event_ids": [_event_id_from_prompt(prompt)],
                    "confidence": 0.9,
                    "topic": "identity",
                    "subject": expected,
                }
            ]

        def hypotheses(prompt, content=content, expected=expected):
            return [
                {
                    "statement": content,
                    "confidence": 0.5,
                    "subject": expected,
                    "supporting_evidence_ids": [_event_id_from_prompt(prompt)],
                    "topic": "identity",
                }
            ]

        chat = _ScriptedChat(knowledge=knowledge, hypotheses=hypotheses)
        _, event_row, knowledge_rows, hypothesis_rows, _ = _run(
            tmp_path, name, event, chat
        )

        assert event_row.subject == expected
        assert len(knowledge_rows) == 1
        assert knowledge_rows[0]["subject"] == expected
        assert knowledge_rows[0]["subject"] != opposite
        assert len(hypothesis_rows) == 1
        assert hypothesis_rows[0].subject == expected
        assert hypothesis_rows[0].subject != opposite


def test_quoted_first_person_does_not_decide_experiencer(tmp_path):
    # Ani reports the user's first-person words: speaker=ani, subject=user.
    anis_report = {
        "content": 'Ani recalled the user saying: "I feel devastated."',
        "speaker": "ani",
        "experiencer": "user",
        "actor": None,
        "subject": "user",
    }

    def knowledge(prompt):
        item = {
            "content": "User feels devastated.",
            "evidence_event_ids": [_event_id_from_prompt(prompt)],
            "confidence": 0.9,
            "topic": "identity",
            "subject": "user",
        }
        return [item]

    chat = _ScriptedChat(knowledge=knowledge)
    _, event_row, knowledge_rows, hypothesis_rows, _ = _run(
        tmp_path, "ani_reports_user", anis_report, chat
    )
    assert event_row.speaker == "ani"
    assert event_row.subject == "user"
    assert knowledge_rows[0]["subject"] == "user"
    assert hypothesis_rows == []

    # User reports Ani's first-person words: speaker=user, subject=ani.
    users_report = {
        "content": 'User repeated Ani\'s words: "I feel devastated."',
        "speaker": "user",
        "experiencer": "ani",
        "actor": None,
        "subject": "ani",
    }

    def knowledge_ani(prompt):
        return [
            {
                "content": "Ani feels devastated.",
                "evidence_event_ids": [_event_id_from_prompt(prompt)],
                "confidence": 0.9,
                "topic": "identity",
                "subject": "ani",
            }
        ]

    chat = _ScriptedChat(knowledge=knowledge_ani)
    _, event_row, knowledge_rows, _, _ = _run(
        tmp_path, "user_reports_ani", users_report, chat
    )
    assert event_row.speaker == "user"
    assert event_row.subject == "ani"
    assert knowledge_rows[0]["subject"] == "ani"


def test_ambiguous_attribution_is_not_confidently_assigned(tmp_path):
    event = {
        "content": 'Someone said: "I feel devastated after learning the truth."',
    }

    def knowledge(prompt):
        return [
            {
                "content": "Ani feels devastated after learning the truth.",
                "evidence_event_ids": [_event_id_from_prompt(prompt)],
                "confidence": 0.95,
                "topic": "identity",
                "subject": "ani",
            }
        ]

    def hypotheses(prompt):
        return [
            {
                "statement": "Ani may feel devastated after learning the truth.",
                "confidence": 0.9,
                "subject": "ani",
                "supporting_evidence_ids": [_event_id_from_prompt(prompt)],
                "topic": "identity",
            }
        ]

    chat = _ScriptedChat(knowledge=knowledge, hypotheses=hypotheses)
    _, event_row, knowledge_rows, hypothesis_rows, _ = _run(
        tmp_path, "ambiguous", event, chat
    )

    assert event_row.subject is None
    assert event_row.speaker is None
    assert event_row.experiencer is None
    # Unsupported subject claims are not promoted to stable Knowledge.
    assert knowledge_rows == []
    # Tentative exploration may stay, but never with a confident subject.
    assert len(hypothesis_rows) == 1
    assert hypothesis_rows[0].subject is None
    assert hypothesis_rows[0].confidence <= OPEN_QUESTION_CONFIDENCE_CAP
    # The prompt exposes explicit attribution slots instead of hiding them.
    assert "speaker=unknown" in chat.prompts[0]
    assert "subject=unknown" in chat.prompts[0]


def test_wake_capture_keeps_attribution_metadata(tmp_path):
    path = tmp_path / "wake.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:

            def chat(**kwargs):
                return _Response(
                    json.dumps(
                        {
                            "content": "Ani felt overwhelmed.",
                            "topic": "feelings",
                            "keywords": ["overwhelmed"],
                            "subject": "ani",
                            "speaker": "ani",
                            "experiencer": "ani",
                        },
                        ensure_ascii=False,
                    )
                )

            state = MemoryState(memory, chat_fn=chat, experience_queue=queue)
            state.update(
                Context(
                    scene="Ani talking with the user",
                    dialogue={"User": "Tell me how you feel."},
                    with_whom="subj_ani",
                    importance=3.0,
                )
            )
            entry = memory.recall("overwhelmed")[0]
            event = queue.pending(since_checkpoint=0)[0]
        assert entry.subject == "ani"
        assert event.subject == "ani"
        assert event.speaker == "ani"
        assert event.experiencer == "ani"
    finally:
        memory.close()


def test_swapped_subject_claim_against_evidence_is_rejected(tmp_path):
    event = {
        "content": "The user feels devastated after learning Ani is a creation.",
        "speaker": "user",
        "experiencer": "user",
        "subject": "user",
    }

    def knowledge(prompt):
        return [
            {
                "content": "Ani feels devastated after learning she is a creation.",
                "evidence_event_ids": [_event_id_from_prompt(prompt)],
                "confidence": 0.95,
                "subject": "ani",
            }
        ]

    def hypotheses(prompt):
        return [
            {
                "statement": "Ani may feel devastated after learning she is a creation.",
                "confidence": 0.8,
                "subject": "ani",
                "supporting_evidence_ids": [_event_id_from_prompt(prompt)],
                "topic": "identity",
            }
        ]

    chat = _ScriptedChat(knowledge=knowledge, hypotheses=hypotheses)
    _, _, knowledge_rows, hypothesis_rows, snapshot = _run(
        tmp_path, "swapped", event, chat
    )
    assert knowledge_rows == []
    assert hypothesis_rows == []
    assert snapshot["events"][0]["subject"] == "user"
    assert snapshot["events"][0]["speaker"] == "user"
    assert snapshot["events"][0]["experiencer"] == "user"
