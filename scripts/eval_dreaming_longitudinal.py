"""Longitudinal Wake -> Dreaming acceptance evaluation (#63).

Runs several Wake/Dreaming rounds on a temporary store and checks that Ani
retains important experiences, forms new knowledge, revises old judgments,
does not repeat invalid hypotheses, reactivates old open questions, and keeps
every change traceable to a Run, evidence and version history.

Both a deterministic fake model and a real model (or any injected callable)
are supported. By default it uses a ``TemporaryDirectory`` and never touches
``data/``. Run standalone with::

    python scripts/eval_dreaming_longitudinal.py --mode fake
    python scripts/eval_dreaming_longitudinal.py --mode real
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from brain. import Memory  # noqa: E402
from brain..attribution import event_subject  # noqa: E402
from brain..dreaming.consolidation import MEMORY_CHANGE_OPERATIONS
from brain..dreaming.forgetting import ForgettingPolicy
from brain..dreaming.queue import ExperienceQueue
from brain..dreaming.run import Dreaming
from brain..dreaming.store import DreamingStore
from brain..dreaming.verification import ReflectionBudget
from config.models import LLM

_ATTR_PREFIX = r"(?:(?:speaker|experiencer|actor|subject)=[^|]* \| )*"
_EARLY_EVENT_LINE_RE = re.compile(
    r"^- id=(?P<id>[^\s|]+) \| time=[^|]+ \| importance=[^|]+ \| "
    rf"{_ATTR_PREFIX}(?P<content>.+)$",
    re.MULTILINE,
)
_LATE_EVENT_LINE_RE = re.compile(
    r"^- event_id=(?P<id>[^\s|]+) \| time=[^|]+ \| importance=[^|]+ \| "
    rf"{_ATTR_PREFIX}(?P<content>.+)$",
    re.MULTILINE,
)
_EARLY_MEMORY_LINE_RE = re.compile(
    r"^- id=(?P<id>[^\s|]+) \| version=[^|]+ \| "
    rf"(?:subject=[^|]* \| )?(?P<content>.+)$",
    re.MULTILINE,
)
_LATE_MEMORY_LINE_RE = re.compile(
    r"^- memory_id=(?P<id>[^\s|]+) \| topic=[^|]* \| "
    rf"(?:subject=[^|]* \| )?(?P<content>.+)$",
    re.MULTILINE,
)
_STATEMENT_RE = re.compile(r"^- statement=(?P<statement>.+)$", re.MULTILINE)


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


def _events_from_prompt(prompt: str) -> list[tuple[str, str]]:
    matches = list(_EARLY_EVENT_LINE_RE.finditer(prompt))
    if not matches:
        matches = list(_LATE_EVENT_LINE_RE.finditer(prompt))
    return [(match.group("id"), match.group("content").strip()) for match in matches]


def _event_subjects_from_prompt(prompt: str) -> dict[str, str]:
    event_ids = {item_id for item_id, _ in _events_from_prompt(prompt)}
    subjects: dict[str, str] = {}
    for match in re.finditer(
        r"^- (?:event_id|id)=(?P<id>[^\s|]+) \| (?P<rest>.+)$",
        prompt,
        re.MULTILINE,
    ):
        item_id = match.group("id")
        if item_id not in event_ids:
            continue
        subject_match = re.search(r"subject=([^|]+)", match.group("rest"))
        if subject_match is None:
            continue
        subject = subject_match.group(1).strip()
        if subject and subject.lower() not in ("unknown", "none", "null"):
            subjects[item_id] = subject
    return subjects


def _memories_from_prompt(prompt: str) -> list[tuple[str, str]]:
    matches = list(_EARLY_MEMORY_LINE_RE.finditer(prompt))
    if not matches:
        matches = list(_LATE_MEMORY_LINE_RE.finditer(prompt))
    return [(match.group("id"), match.group("content").strip()) for match in matches]


def _find_id(items: list[tuple[str, str]], needle: str) -> str | None:
    for item_id, content in items:
        if needle.lower() in content.lower():
            return item_id
    return None


class FakeLongitudinalChat:
    """Deterministic scripted model for the longitudinal evaluation scenario."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        if "You consolidate Ani's long-term memory" in prompt:
            content = self._consolidation(prompt)
        elif "You are exploring Ani's experiences" in prompt:
            content = self._exploration(prompt)
        elif "You are verifying a tentative Hypothesis" in prompt:
            content = self._verification(prompt)
        else:
            content = json.dumps({}, ensure_ascii=False)
        return _Response(content)

    def _consolidation(self, prompt: str) -> str:
        events = _events_from_prompt(prompt)
        memories = _memories_from_prompt(prompt)
        subjects = _event_subjects_from_prompt(prompt)
        knowledge: list[dict[str, Any]] = []
        changes: list[dict[str, Any]] = []
        core_proposals: list[dict[str, Any]] = []
        for event_id, content in events:
            if "adopted a cat named Miso" in content:
                item = {
                    "content": "User adopted a cat named Miso.",
                    "evidence_event_ids": [event_id],
                    "confidence": 0.9,
                    "topic": "pets",
                    "keywords": ["Miso", "cat"],
                }
                if event_id in subjects:
                    item["subject"] = subjects[event_id]
                knowledge.append(item)
                sister_id = _find_id(memories, "sister Mia")
                if sister_id:
                    core_proposals.append(
                        {
                            "memory_id": sister_id,
                            "reason": "Mia is central to the user's long-term life.",
                            "evidence_ids": [event_id],
                        }
                    )
            if "Miso is actually a dog" in content:
                miso_id = _find_id(memories, "Miso")
                if miso_id:
                    changes.append(
                        {
                            "operation": "revise",
                            "target_memory_ids": [miso_id],
                            "proposed_content": "User adopted a pet named Miso.",
                            "change_reason": "User corrected what kind of pet Miso is",
                            "evidence_ids": [event_id],
                            "confidence": 0.92,
                            "disputed": False,
                        }
                    )
            if "walk in the park" in content:
                item = {
                    "content": "User walks Miso in the park.",
                    "evidence_event_ids": [event_id],
                    "confidence": 0.85,
                    "topic": "pets",
                    "keywords": ["Miso", "park"],
                }
                if event_id in subjects:
                    item["subject"] = subjects[event_id]
                knowledge.append(item)
        return json.dumps(
            {
                "knowledge": knowledge,
                "memory_changes": changes,
                "core_memory_proposals": core_proposals,
            },
            ensure_ascii=False,
        )

    def _exploration(self, prompt: str) -> str:
        events = _events_from_prompt(prompt)
        subjects = _event_subjects_from_prompt(prompt)
        hypotheses: list[dict[str, Any]] = []
        questions: list[dict[str, Any]] = []
        for event_id, content in events:
            if "adopted a cat named Miso" in content:
                hypothesis_item = {
                    "statement": "User may prefer cats over dogs.",
                    "confidence": 0.4,
                    "supporting_evidence_ids": [event_id],
                    "topic": "pets",
                }
                if event_id in subjects:
                    hypothesis_item["subject"] = subjects[event_id]
                hypotheses.append(hypothesis_item)
                questions.append(
                    {
                        "question": "Will Miso get along with Mia?",
                        "related_evidence_ids": [event_id],
                        "current_hypothesis": "Miso and Mia may become companions.",
                        "topic": "pets",
                    }
                )
            if "Miso is actually a dog" in content:
                # Intentionally repeats the previously abandoned hypothesis; the
                # acceptance run must not store it again.
                hypothesis_item = {
                    "statement": "User may prefer cats over dogs.",
                    "confidence": 0.4,
                    "supporting_evidence_ids": [event_id],
                    "topic": "pets",
                }
                if event_id in subjects:
                    hypothesis_item["subject"] = subjects[event_id]
                hypotheses.append(hypothesis_item)
                questions.append(
                    {
                        "question": "Is Miso a cat or a dog?",
                        "related_evidence_ids": [event_id],
                        "current_hypothesis": "Miso's species was corrected.",
                        "topic": "pets",
                    }
                )
        return json.dumps(
            {
                "associations": [],
                "hypotheses": hypotheses,
                "open_questions": questions,
            },
            ensure_ascii=False,
        )

    def _verification(self, prompt: str) -> str:
        statement_match = _STATEMENT_RE.search(prompt)
        statement = (
            statement_match.group("statement").strip() if statement_match else ""
        )
        return json.dumps(
            {
                "decision": "abandon",
                "statement": statement,
                "confidence": 0.1,
                "supporting_evidence_ids": [],
                "contradicting_evidence_ids": [],
                "related_memory_ids": [],
                "question": None,
                "rationale": "A single observation is not enough to infer a preference.",
                "continue_reflection": False,
                "prediction_validated": False,
                "search_query": "",
                "counter_query": "",
            },
            ensure_ascii=False,
        )


@dataclass(frozen=True)
class EvaluationCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class LongitudinalReport:
    mode: str
    rounds: int
    run_ids: tuple[str, ...]
    checks: tuple[EvaluationCheck, ...]

    @property
    def ok(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "rounds": self.rounds,
            "ok": self.ok,
            "run_ids": list(self.run_ids),
            "checks": [
                {
                    "name": check.name,
                    "passed": check.passed,
                    "detail": check.detail,
                }
                for check in self.checks
            ],
        }

    def to_text(self) -> str:
        lines = [
            f"Longitudinal Dreaming evaluation ({self.mode}, {self.rounds} rounds)"
            f" -> {'PASS' if self.ok else 'FAIL'}",
            f"runs: {', '.join(self.run_ids)}",
        ]
        for check in self.checks:
            mark = "PASS" if check.passed else "FAIL"
            lines.append(f"[{mark}] {check.name}: {check.detail}")
        return "\n".join(lines)


def _check_inside_data(path: Path) -> None:
    resolved = path.resolve()
    data_root = (Path.cwd() / "data").resolve()
    if resolved == data_root or data_root in resolved.parents:
        raise ValueError("evaluation must never read or write data/")


def _memory_importance(memory: dict[str, Any]) -> float:
    try:
        return float(memory.get("importance") or 0.0)
    except TypeError, ValueError:
        return 0.0


def _rank_source_memories(
    memories: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ordered = sorted(memories, key=lambda item: str(item.get("id") or ""))
    return sorted(
        ordered,
        key=lambda item: (
            _memory_importance(item),
            str(item.get("updated_at") or item.get("happened_at") or ""),
        ),
        reverse=True,
    )


def _source_scenario(
    store: DreamingStore,
) -> tuple[list[tuple[str, float, str | None, list[str], str | None]], str, str]:
    """Build events from existing active memories instead of the Miso fixture."""
    active = [
        memory
        for memory in store.memory_snapshot()
        if memory.get("id")
        and str(memory.get("content") or "").strip()
        and memory.get("lifecycle_state") not in ("merged", "rolled_back", "dormant")
    ]
    if not active:
        raise ValueError(
            "source database has no active memories to build an evaluation "
            "scenario from"
        )
    ranked = _rank_source_memories(active)
    core_memory = next(
        (memory for memory in ranked if memory.get("core_kind")),
        ranked[0],
    )
    core_target_id = str(core_memory["id"])
    core_expected_content = str(core_memory["content"])

    event_sources = [
        memory for memory in ranked if str(memory["id"]) != core_target_id
    ] or [core_memory]
    seen_contents: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for memory in event_sources:
        content = str(memory["content"]).strip()
        if content in seen_contents:
            continue
        seen_contents.add(content)
        chosen.append(memory)
        if len(chosen) >= 3:
            break
    if not chosen:
        raise ValueError("source database has no memories usable as evaluation events")

    events = []
    for memory in chosen:
        content = str(memory["content"]).strip()
        importance = _memory_importance(memory) or 2.0
        subject = memory.get("subject")
        events.append(
            (
                content,
                importance,
                memory.get("topic"),
                list(memory.get("keywords") or ()),
                memory.get("with_whom"),
                None,
                subject,
                None,
                subject,
            )
        )
    return events, core_target_id, core_expected_content


def _evaluate_scenario(
    path: Path,
    *,
    mode: str,
    chat_fn: Callable[..., object],
    rounds: int,
    strict_scenario: bool = True,
    use_source_memories: bool = False,
) -> tuple[tuple[str, ...], tuple[EvaluationCheck, ...]]:
    base_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    clock = {"now": base_time}
    run_ids: list[str] = []
    core_target_id: str | None = None
    core_expected_content = "User's sister Mia lives in Kyoto."
    memory = Memory(path, clock=lambda: clock["now"])
    try:
        with ExperienceQueue(memory, clock=lambda: clock["now"]) as queue:
            with DreamingStore(path, clock=lambda: clock["now"]) as store:
                if use_source_memories:
                    events, core_target_id, core_expected_content = _source_scenario(
                        store
                    )
                else:
                    core_target_id = memory.remember(
                        "User's sister Mia lives in Kyoto.",
                        topic="family",
                        keywords=["Mia", "sister"],
                        happened_at=(base_time - timedelta(days=1)).isoformat(),
                    )
                    # A low-value, very old ordinary memory should decay.
                    memory.remember(
                        "User once saw a bus.",
                        topic="trivia",
                        happened_at=(base_time - timedelta(days=500)).isoformat(),
                    )
                    events = [
                        (
                            "User adopted a cat named Miso.",
                            2.5,
                            "pets",
                            ["Miso", "cat"],
                            None,
                            "user",
                            "user",
                            "user",
                            "user",
                        ),
                        (
                            "User learned Miso is actually a dog, not a cat.",
                            2.0,
                            "pets",
                            ["Miso", "dog"],
                            None,
                            "user",
                            "user",
                            None,
                            "user",
                        ),
                        (
                            "User took Miso for a walk in the park.",
                            1.5,
                            "pets",
                            ["Miso", "park"],
                            None,
                            "user",
                            "user",
                            "user",
                            "user",
                        ),
                    ]
                if not strict_scenario and core_target_id is not None:
                    # Real-model runs should not fail merely because the model
                    # did not emit a scripted core proposal; the user-pinned
                    # protection path is deterministic and still tests decay.
                    core_record = store.get_memory_record(core_target_id)
                    if core_record is not None and not core_record.get("core_kind"):
                        store.mark_core_memory(
                            core_target_id,
                            kind="user_pinned",
                            reason="evaluation scenario important memory",
                            now=base_time.isoformat(),
                        )
                run_prefix = f"longitudinal-{uuid.uuid4().hex[:8]}"
                budget = ReflectionBudget(min_rounds=1, max_rounds=2)
                with Dreaming(
                    memory,
                    chat_fn=chat_fn,
                    model=LLM,
                    clock=lambda: clock["now"],
                    reflection_budget=budget,
                    forgetting_policy=ForgettingPolicy(),
                    store=store,
                ) as dreaming:
                    for index in range(rounds):
                        (
                            content,
                            importance,
                            topic,
                            keywords,
                            with_whom,
                            speaker,
                            experiencer,
                            actor,
                            subject,
                        ) = events[index % len(events)]
                        clock["now"] = base_time + timedelta(days=120 * index)
                        queue.enqueue(
                            content,
                            importance=importance,
                            source_id=f"wake-{index}",
                            timestamp=clock["now"].isoformat(),
                            topic=topic,
                            keywords=keywords,
                            with_whom=with_whom,
                            speaker=speaker,
                            experiencer=experiencer,
                            actor=actor,
                            subject=subject,
                        )
                        run_id = f"{run_prefix}-{index + 1}"
                        result = dreaming.run_once(run_id=run_id)
                        run_ids.append(run_id)
                        if index == 0:
                            for proposal_id in result.core_proposal_ids:
                                store.accept_core_memory_proposal(
                                    proposal_id,
                                    decided_at=clock["now"].isoformat(),
                                )
                checks = _collect_checks(
                    store,
                    core_target_id=core_target_id,
                    core_expected_content=core_expected_content,
                    run_ids=run_ids,
                    strict_scenario=strict_scenario,
                )
                return tuple(run_ids), checks
    finally:
        memory.close()


def _collect_checks(
    store: DreamingStore,
    *,
    core_target_id: str | None,
    core_expected_content: str = "User's sister Mia lives in Kyoto.",
    run_ids: list[str],
    strict_scenario: bool = True,
) -> tuple[EvaluationCheck, ...]:
    checks: list[EvaluationCheck] = []
    memories = {item["id"]: item for item in store.memory_snapshot()}
    all_versions = []
    for memory_id in memories:
        all_versions.extend(store.memory_versions_for(memory_id))
    hypotheses = store.list_hypotheses()
    questions = store.list_open_questions()
    changes = store.list_memory_changes()
    core_proposals = store.list_core_memory_proposals()

    core = memories.get(core_target_id or "")
    checks.append(
        EvaluationCheck(
            "long_term_important_retained",
            bool(
                core
                and core.get("core_kind")
                and core.get("lifecycle_state") == "active"
                and core.get("content") == core_expected_content
            ),
            f"core record={core.get('lifecycle_state') if core else None}, "
            f"core_kind={core.get('core_kind') if core else None}",
        )
    )

    if strict_scenario:
        knowledge = [
            item
            for item in memories.values()
            if item.get("type") == "knowledge" and "Miso" in str(item.get("content"))
        ]
        checks.append(
            EvaluationCheck(
                "new_knowledge_formed",
                bool(knowledge),
                f"knowledge memories={[item['content'] for item in knowledge]}",
            )
        )
    else:
        fresh_knowledge_ids = {
            version.memory_id
            for version in all_versions
            if version.dreaming_run_id in run_ids and version.previous_content is None
        }
        knowledge = [
            item
            for item in memories.values()
            if item.get("type") == "knowledge" and item["id"] in fresh_knowledge_ids
        ]
        checks.append(
            EvaluationCheck(
                "new_knowledge_formed",
                bool(knowledge),
                f"knowledge memories from this evaluation="
                f"{[item['content'] for item in knowledge]}",
            )
        )

    if strict_scenario:
        miso_id = next(
            (
                item["id"]
                for item in memories.values()
                if "Miso" in str(item.get("content"))
            ),
            None,
        )
        miso_versions = store.memory_versions_for(miso_id) if miso_id else []
        revised = [
            version
            for version in miso_versions
            if version.change_reason and "revise" in version.change_reason
        ]
        checks.append(
            EvaluationCheck(
                "old_judgment_revised",
                bool(revised) and len(miso_versions) >= 2,
                f"versions={[(v.version, v.previous_content, v.new_content) for v in miso_versions]}",
            )
        )
    else:
        revised_changes = [
            change
            for change in changes
            if change.operation in MEMORY_CHANGE_OPERATIONS
            and change.status in ("auto_committed", "accepted")
        ]
        revised_versions = [
            version
            for version in all_versions
            if version.change_reason
            and any(
                version.change_reason.startswith(f"{operation}:")
                for operation in MEMORY_CHANGE_OPERATIONS
            )
        ]
        checks.append(
            EvaluationCheck(
                "old_judgment_revised",
                bool(revised_changes or revised_versions),
                f"changes={[(c.operation, c.status) for c in changes]}, "
                f"revised_versions={len(revised_versions)}",
            )
        )

    if strict_scenario:
        repeated = [
            item
            for item in hypotheses
            if " ".join(item.statement.lower().split())
            == "user may prefer cats over dogs."
        ]
        checks.append(
            EvaluationCheck(
                "no_repeated_invalid_hypotheses",
                len(repeated) == 1 and repeated[0].status == "abandoned",
                f"matching hypotheses={[(h.id, h.status) for h in repeated]}",
            )
        )
    else:
        by_statement: dict[str, list] = defaultdict(list)
        for item in hypotheses:
            by_statement[" ".join(item.statement.lower().split())].append(item)
        repeated_groups = {
            statement: rows
            for statement, rows in by_statement.items()
            if len(rows) > 1
            and any(row.status in ("refuted", "abandoned") for row in rows)
        }
        checks.append(
            EvaluationCheck(
                "no_repeated_invalid_hypotheses",
                not repeated_groups,
                f"hypotheses={[(h.statement, h.status) for h in hypotheses]}, "
                f"repeated_invalid={ {k: [r.status for r in v] for k, v in repeated_groups.items()} }",
            )
        )

    reactivated = [
        item
        for item in questions
        if item.status == "reactivated" and item.reactivated_by_run_id
    ]
    checks.append(
        EvaluationCheck(
            "old_question_reactivated",
            bool(reactivated),
            f"reactivated={[(q.id, q.status, q.reactivated_by_run_id) for q in reactivated]}",
        )
    )

    trace_problems: list[str] = []
    for version in all_versions:
        if not version.dreaming_run_id or not version.evidence_ids:
            trace_problems.append(
                f"version {version.version} of {version.memory_id} lacks run/evidence"
            )
    for change in changes:
        if not change.dreaming_run_id or not change.evidence_ids:
            trace_problems.append(f"change {change.id} lacks run/evidence")
    for proposal in core_proposals:
        if not proposal.dreaming_run_id or not proposal.evidence_ids:
            trace_problems.append(f"core proposal {proposal.id} lacks run/evidence")
    for question in reactivated:
        if not question.reactivated_by_run_id:
            trace_problems.append(f"reactivated question {question.id} lacks run")
    checks.append(
        EvaluationCheck(
            "all_changes_traceable",
            not trace_problems,
            f"versions={len(all_versions)}, changes={len(changes)}, "
            f"core_proposals={len(core_proposals)}, problems={trace_problems}",
        )
    )

    runs = {run["id"]: run for run in store.list_runs(status="completed")}
    checkpoints = [
        int(runs[rid].get("output_checkpoint") or 0) for rid in run_ids if rid in runs
    ]
    monotonic = all(
        left <= right for left, right in zip(checkpoints, checkpoints[1:])
    ) and len(checkpoints) == len(run_ids)
    pending = store.pending_events(since_checkpoint=0)
    checks.append(
        EvaluationCheck(
            "checkpoint_monotonic_events_processed",
            monotonic and not pending,
            f"checkpoints={checkpoints}, pending_events={len(pending)}",
        )
    )

    event_subjects: dict[str, str] = {}
    for run in store.list_runs(status="completed"):
        snapshot = run.get("snapshot") or {}
        if not isinstance(snapshot, dict):
            continue
        for event in snapshot.get("events", []):
            if not isinstance(event, dict) or not event.get("id"):
                continue
            subject = event_subject(event)
            if subject is not None:
                event_subjects[str(event["id"])] = subject
    memory_subjects = {
        str(memory["id"]): memory.get("subject")
        for memory in memories.values()
        if memory.get("subject")
    }
    attribution_problems: list[str] = []
    for memory in memories.values():
        if memory.get("type") != "knowledge" or not memory.get("subject"):
            continue
        for evidence in store.evidence_for_memory(str(memory["id"])):
            if evidence.get("evidence_type") != "experience_event":
                continue
            evidenced = event_subjects.get(str(evidence.get("source_event_id")))
            if evidenced is not None and evidenced != memory.get("subject"):
                attribution_problems.append(
                    f"knowledge {memory['id']} subject={memory.get('subject')} "
                    f"contradicts event subject={evidenced}"
                )
    for hypothesis in hypotheses:
        subject = hypothesis.subject
        if not subject:
            continue
        cited = [
            event_subjects[event_id]
            for event_id in (
                *hypothesis.supporting_evidence_ids,
                *hypothesis.contradicting_evidence_ids,
            )
            if event_id in event_subjects
        ]
        cited.extend(
            memory_subjects[memory_id]
            for memory_id in hypothesis.related_memory_ids
            if memory_id in memory_subjects
        )
        if any(item != subject for item in cited):
            attribution_problems.append(
                f"hypothesis {hypothesis.id} subject={subject} contradicts "
                f"evidence subjects={cited}"
            )
        elif not cited:
            attribution_problems.append(
                f"hypothesis {hypothesis.id} subject={subject} has no "
                "attribution evidence"
            )
    checks.append(
        EvaluationCheck(
            "subject_attribution_consistent",
            not attribution_problems,
            f"events={len(event_subjects)}, problems={attribution_problems}",
        )
    )
    return tuple(checks)


def run_longitudinal_evaluation(
    *,
    mode: str = "fake",
    chat_fn: Callable[..., object] | None = None,
    model: str = LLM,
    rounds: int = 3,
    db_path: str | Path | None = None,
    source_db: str | Path | None = None,
    use_source_memories: bool | None = None,
) -> LongitudinalReport:
    """Run the reproducible longitudinal evaluation on a temporary store.

    ``source_db`` is only ever read to copy into a working path; the source
    file is never opened for writing. ``db_path`` is the destination working
    path when given and may not live under ``data/``.

    ``use_source_memories`` builds the evaluation events from existing active
    memories in the copied database instead of injecting the Miso fixture.
    When left as ``None`` it is enabled automatically for non-fake modes with
    a ``source_db``; fake mode keeps the deterministic scripted scenario.
    """
    if rounds < 2:
        raise ValueError("longitudinal evaluation needs at least 2 rounds")
    if mode not in ("fake", "real", "injected"):
        raise ValueError(f"unknown evaluation mode {mode!r}")
    if chat_fn is None:
        if mode == "real":
            from ollama import chat as ollama_chat

            chat_fn = ollama_chat
        else:
            chat_fn = FakeLongitudinalChat()
            mode = "fake" if mode == "fake" else "injected"

    destination: Path | None = None
    if db_path is not None:
        destination = Path(db_path)
        _check_inside_data(destination)

    source: Path | None = None
    if source_db is not None:
        source = Path(source_db)
        if not source.is_file():
            raise FileNotFoundError(source)
        if destination is not None and destination.resolve() == source.resolve():
            raise ValueError("db_path must not be the same file as source_db")

    strict_scenario = mode == "fake"
    if use_source_memories is None:
        use_source_memories = source is not None and mode != "fake"
    if use_source_memories and source is None:
        raise ValueError("use_source_memories requires source_db")
    if destination is not None:
        if source is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
        run_ids, checks = _evaluate_scenario(
            destination,
            mode=mode,
            chat_fn=chat_fn,
            rounds=rounds,
            strict_scenario=strict_scenario,
            use_source_memories=bool(use_source_memories),
        )
        return LongitudinalReport(mode, rounds, run_ids, checks)

    with tempfile.TemporaryDirectory(prefix="ani-dreaming-eval-") as tmp:
        path = Path(tmp) / "memory.sqlite3"
        if source is not None:
            shutil.copy2(source, path)
        run_ids, checks = _evaluate_scenario(
            path,
            mode=mode,
            chat_fn=chat_fn,
            rounds=rounds,
            strict_scenario=strict_scenario,
            use_source_memories=bool(use_source_memories),
        )
    return LongitudinalReport(mode, rounds, run_ids, checks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the longitudinal Wake -> Dreaming evaluation."
    )
    parser.add_argument(
        "--mode",
        choices=("fake", "real"),
        default="fake",
        help="fake scripted model or real configured model.",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional explicit working DB path (data/ is rejected).",
    )
    parser.add_argument(
        "--source-db",
        type=Path,
        default=None,
        help="Existing memory SQLite file to copy before evaluating; "
        "the source is never modified.",
    )
    parser.add_argument(
        "--from-source",
        action="store_true",
        default=None,
        help="Use existing memories from --source-db as evaluation events "
        "instead of the built-in Miso fixture (auto for --mode real).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report.")
    args = parser.parse_args(argv)
    report = run_longitudinal_evaluation(
        mode=args.mode,
        rounds=args.rounds,
        db_path=args.db,
        source_db=args.source_db,
        use_source_memories=args.from_source,
    )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.to_text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
