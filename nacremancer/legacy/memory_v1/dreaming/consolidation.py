"""Conservative consolidation prompt and structured-output validation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from brain..attribution import (
    collect_attribution_subjects,
    format_attribution,
    normalize_attribution,
    resolve_subject,
)
from brain..dreaming.models import (
    CoreMemoryProposal,
    KnowledgeCandidate,
    MemoryChangeProposal,
)

MEMORY_CHANGE_OPERATIONS = ("merge", "compress", "reinterpret", "revise")
#: Changes at/above this confidence and not marked disputed auto-commit;
#: anything lower or contested is staged for explicit review (#58).
AUTO_COMMIT_MIN_CONFIDENCE = 0.8


class DreamingProposalError(ValueError):
    """Raised when the consolidation model output is unusable as a whole."""


def estimate_prompt_tokens(text: str) -> int:
    """Cheap conservative prompt token estimate shared by prompt builders."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _bounded_lines(
    lines: list[str],
    max_tokens: int,
    *,
    label: str = "entries",
) -> str:
    """Keep as many newest lines as fit in a model context budget."""
    if not lines:
        return "(none)"
    if max_tokens <= 0:
        return f"(omitted {len(lines)} {label} due to prompt budget)"
    chosen: list[str] = []
    used = 0
    for line in reversed(lines):
        cost = estimate_prompt_tokens(line) + 1
        if used + cost > max_tokens:
            break
        chosen.append(line)
        used += cost
    chosen.reverse()
    if not chosen:
        return f"(omitted {len(lines)} {label} due to prompt budget)"
    omitted = len(lines) - len(chosen)
    if omitted:
        chosen.insert(
            0,
            f"... ({omitted} older {label} omitted due to prompt budget) ...",
        )
    return "\n".join(chosen)


def build_consolidation_prompt(snapshot: dict[str, Any]) -> str:
    """Build the low-creativity prompt for Replay + Knowledge consolidation."""
    events = snapshot.get("events", [])
    memories = snapshot.get("memories", [])
    event_lines = [
        f"- id={event.get('id')} | time={event.get('timestamp')} | "
        f"importance={event.get('importance')} | "
        f"{format_attribution(event)} | {event.get('content')}"
        for event in events
    ]
    memory_lines = [
        f"- id={memory.get('id')} | version={memory.get('version')} | "
        f"subject={normalize_attribution(memory.get('subject')) or 'unknown'} | "
        f"{memory.get('content')}"
        for memory in memories
        if memory.get("content")
    ]
    # Keep the whole request under small local-model context windows (4096)
    # while leaving room for the JSON completion. New events are kept first;
    # existing memories are filled into the remaining prompt budget.
    events_block = _bounded_lines(event_lines, 1700, label="events")
    memory_budget = max(150, 2200 - estimate_prompt_tokens(events_block))
    memories_block = _bounded_lines(memory_lines, memory_budget, label="memories")
    return (
        "You consolidate Ani's long-term memory during a private dreaming run.\n\n"
        "Read the new experience events and the existing long-term memories. "
        "Extract only stable Knowledge: facts, experiences, or settled "
        "understandings directly supported by the new events. Do NOT produce "
        "hypotheses, guesses, associations, or open questions in this stage.\n\n"
        "Subject attribution (mandatory):\n"
        "- Dreaming is Ani's private process, but Ani is not automatically the "
        "subject of every experience or memory.\n"
        "- Keep these roles distinct: speaker (who said/wrote it), experiencer "
        "(whose thought, feeling, or event it is), actor (who acted), subject "
        "(whose experience or state the item describes). They are not identical.\n"
        "- Use the explicit attribution metadata on every event/memory line. "
        "Quoted speech or first-person pronouns do NOT decide the experiencer.\n"
        '- Every Knowledge item must include a subject field: "ani", "user", '
        "or null when attribution is unclear. Never swap Ani's and the user's "
        "experiences. If the evidence does not support a subject, use null "
        "instead of guessing.\n\n"
        "Strict rules:\n"
        '- Output ONLY JSON: {"knowledge": [ ... ]}.\n'
        "- Every knowledge item MUST cite at least one event id from the NEW "
        'experience events in "evidence_event_ids". Never invent ids.\n'
        "- If an idea is uncertain or only speculation, omit it. Do not upgrade "
        "a guess to a fact because it sounds fluent.\n"
        "- Do not duplicate an existing long-term memory unless the new event "
        "clearly adds something new.\n"
        '- If nothing is supported, return {"knowledge": []}.\n'
        "- Allowed keys per item: content, evidence_event_ids, confidence "
        "(0..1), topic, keywords, subject. Do not add a type other than "
        "knowledge.\n\n"
        "You may also organize EXISTING long-term memories by returning "
        '"memory_changes": [ ... ]. Allowed operations:\n'
        '- "merge": combine duplicate memories (list every duplicate id).\n'
        '- "compress": shorten without losing key details.\n'
        '- "reinterpret": update the interpretation while preserving facts.\n'
        '- "revise": correct or refine an existing understanding.\n'
        "Rules for memory_changes:\n"
        "- Each change MUST list target_memory_ids from the existing memories "
        "(merge needs at least two), a proposed_content, a non-empty "
        "change_reason, and evidence_ids citing NEW event ids and/or existing "
        "memory ids.\n"
        "- Set disputed=true when evidence conflicts or the revision is "
        "controversial; uncertain changes are staged, not guessed.\n"
        "- Do not invent ids. Never rewrite raw experience events.\n"
        "- If no existing memory needs changing, omit memory_changes or return "
        "an empty list.\n\n"
        "You may also propose CORE MEMORY promotions in "
        '"core_memory_proposals": [ ... ]. Each item needs an existing '
        "memory_id, a non-empty reason, and evidence_ids citing NEW event ids "
        "and/or existing memory ids. Ani-proposed core promotions stay pending "
        "until accepted; user-pinned and system-protected promotions are not "
        "invented by the model.\n\n"
        "Schema example:\n"
        '{"knowledge": [{"content": "User adopted a cat named Miso.", '
        '"evidence_event_ids": ["evt-1"], "confidence": 0.9, '
        '"topic": "pets", "keywords": ["cat", "Miso"], "subject": "user"}], '
        '"memory_changes": [{"operation": "merge", '
        '"target_memory_ids": ["mem-1", "mem-2"], '
        '"proposed_content": "Miso is a cat adopted in January.", '
        '"change_reason": "both memories describe the same cat", '
        '"evidence_ids": ["evt-1"], "confidence": 0.9, "disputed": false}]}\n\n'
        f"New experience events:\n{events_block}\n\n"
        f"Existing long-term memories:\n{memories_block}\n\n"
        "JSON:"
    )


def _load_json_object(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise DreamingProposalError("empty model response")
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    start = text.find("{")
    if start == -1:
        raise DreamingProposalError("model response has no JSON object")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise DreamingProposalError(f"invalid JSON from model: {exc}") from exc
    if not isinstance(obj, dict):
        raise DreamingProposalError("model response JSON is not an object")
    return obj


def _clean_keywords(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = raw.split()
    if not isinstance(raw, (list, tuple)):
        return ()
    cleaned: list[str] = []
    for keyword in raw:
        text = str(keyword).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


def parse_consolidation_proposal(
    raw: str | dict[str, Any],
    *,
    valid_event_ids: Iterable[str],
    valid_memory_ids: Iterable[str] = (),
    events: Iterable[dict[str, Any]] | None = None,
    memories: Iterable[dict[str, Any]] | None = None,
) -> list[KnowledgeCandidate]:
    """Validate the model output and keep only evidence-backed Knowledge.

    Top-level shape errors fail the run (nothing advances). Individual items
    that are not Knowledge, have no content, cite no event, or cite an event
    that was not in the snapshot are dropped instead of being promoted.
    """
    candidates, _ = parse_consolidation_result(
        raw,
        valid_event_ids=valid_event_ids,
        valid_memory_ids=valid_memory_ids,
        events=events,
        memories=memories,
    )
    return candidates


def parse_consolidation_result(
    raw: str | dict[str, Any],
    *,
    valid_event_ids: Iterable[str],
    valid_memory_ids: Iterable[str] = (),
    events: Iterable[dict[str, Any]] | None = None,
    memories: Iterable[dict[str, Any]] | None = None,
) -> tuple[list[KnowledgeCandidate], list[MemoryChangeProposal]]:
    """Parse BOTH new Knowledge and existing-memory change proposals."""
    candidates = _parse_knowledge(raw, valid_event_ids=valid_event_ids, events=events)
    changes = _parse_memory_changes(
        raw,
        valid_event_ids=valid_event_ids,
        valid_memory_ids=valid_memory_ids,
    )
    return candidates, changes


def _parse_knowledge(
    raw: str | dict[str, Any],
    *,
    valid_event_ids: Iterable[str],
    events: Iterable[dict[str, Any]] | None = None,
) -> list[KnowledgeCandidate]:
    obj = _load_json_object(raw)
    if "knowledge" not in obj:
        raise DreamingProposalError("missing 'knowledge' list")
    items = obj["knowledge"]
    if not isinstance(items, list):
        raise DreamingProposalError("'knowledge' must be a list")

    valid_ids = {str(event_id) for event_id in valid_event_ids}
    events_by_id = None
    if events is not None:
        events_by_id = {
            str(event.get("id")): event
            for event in events
            if isinstance(event, dict) and event.get("id")
        }
    candidates: list[KnowledgeCandidate] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        # Anything explicitly labelled as a hypothesis/speculation is never
        # promoted to Knowledge, even if it appears in the list.
        item_type = item.get("type")
        if item_type is not None and str(item_type).strip().lower() != "knowledge":
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        content = content.strip()
        raw_event_ids = item.get("evidence_event_ids", item.get("evidence_ids", ()))
        if isinstance(raw_event_ids, str):
            raw_event_ids = [raw_event_ids]
        if not isinstance(raw_event_ids, (list, tuple)):
            raw_event_ids = ()
        evidence_ids: list[str] = []
        for event_id in raw_event_ids:
            text = str(event_id).strip()
            if text in valid_ids and text not in evidence_ids:
                evidence_ids.append(text)
        if not evidence_ids:
            continue
        normalized = " ".join(content.lower().split())
        if normalized in seen:
            continue
        seen.add(normalized)

        confidence_raw = item.get("confidence", 0.7)
        try:
            confidence = float(confidence_raw)
        except TypeError, ValueError:
            confidence = 0.7
        confidence = max(0.0, min(1.0, confidence))

        topic = item.get("topic")
        topic = topic.strip() if isinstance(topic, str) and topic.strip() else None
        declared_subject = normalize_attribution(item.get("subject"))
        subject = declared_subject
        if events_by_id is not None:
            supported = collect_attribution_subjects(
                event_ids=evidence_ids, events_by_id=events_by_id
            )
            resolved, status = resolve_subject(declared_subject, supported)
            if declared_subject is not None and status in (
                "unsupported",
                "conflict",
            ):
                # Never silently assign or swap an unsupported subject into
                # stable Knowledge.
                continue
            subject = resolved
        candidates.append(
            KnowledgeCandidate(
                content=content,
                evidence_event_ids=tuple(evidence_ids),
                confidence=confidence,
                topic=topic,
                keywords=_clean_keywords(item.get("keywords", ())),
                subject=subject,
            )
        )
    return candidates


def parse_core_memory_proposals(
    raw: str | dict[str, Any],
    *,
    valid_memory_ids: Iterable[str],
    valid_event_ids: Iterable[str],
) -> list[CoreMemoryProposal]:
    """Parse Ani-proposed Core Memory promotions (never auto-accepted)."""
    obj = _load_json_object(raw)
    if "core_memory_proposals" not in obj:
        return []
    items = obj["core_memory_proposals"]
    if not isinstance(items, list):
        raise DreamingProposalError("'core_memory_proposals' must be a list")
    valid_memories = {str(item) for item in valid_memory_ids}
    valid_events = {str(item) for item in valid_event_ids}
    valid_refs = valid_memories | valid_events
    proposals: list[CoreMemoryProposal] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        memory_id = item.get("memory_id", item.get("target_memory_id"))
        if not isinstance(memory_id, str) or memory_id.strip() not in valid_memories:
            continue
        memory_id = memory_id.strip()
        reason = item.get("reason", item.get("change_reason"))
        if not isinstance(reason, str) or not reason.strip():
            continue
        raw_refs = item.get("evidence_ids", item.get("evidence_event_ids", ()))
        if isinstance(raw_refs, str):
            raw_refs = [raw_refs]
        if not isinstance(raw_refs, (list, tuple)):
            continue
        evidence_ids: list[str] = []
        for ref in raw_refs:
            text = str(ref).strip()
            if text in valid_refs and text not in evidence_ids:
                evidence_ids.append(text)
        if not evidence_ids:
            continue
        key = (memory_id, " ".join(reason.lower().split()))
        if key in seen:
            continue
        seen.add(key)
        proposals.append(
            CoreMemoryProposal(
                memory_id=memory_id,
                reason=reason.strip(),
                evidence_ids=tuple(evidence_ids),
            )
        )
    return proposals


def _clean_string_list(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return ()
    cleaned: list[str] = []
    for item in raw:
        text = str(item).strip() if isinstance(item, str) else ""
        if text and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


def _parse_memory_changes(
    raw: str | dict[str, Any],
    *,
    valid_event_ids: Iterable[str],
    valid_memory_ids: Iterable[str],
) -> list[MemoryChangeProposal]:
    """Parse memory_changes; malformed/untraceable items are dropped."""
    obj = _load_json_object(raw)
    if "memory_changes" not in obj:
        return []
    items = obj["memory_changes"]
    if not isinstance(items, list):
        raise DreamingProposalError("'memory_changes' must be a list")

    valid_events = {str(event_id) for event_id in valid_event_ids}
    valid_memories = {str(memory_id) for memory_id in valid_memory_ids}
    valid_refs = valid_events | valid_memories
    proposals: list[MemoryChangeProposal] = []
    seen: set[tuple] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        operation = item.get("operation")
        if not isinstance(operation, str):
            continue
        operation = operation.strip().lower()
        if operation not in MEMORY_CHANGE_OPERATIONS:
            continue

        target_ids = _clean_string_list(
            item.get("target_memory_ids", item.get("memory_ids", ()))
        )
        if not target_ids or any(tid not in valid_memories for tid in target_ids):
            continue
        if len(target_ids) != len(set(target_ids)):
            continue
        if operation == "merge":
            if len(target_ids) < 2:
                continue
        elif len(target_ids) != 1:
            continue

        content = item.get("proposed_content", item.get("new_content"))
        if not isinstance(content, str) or not content.strip():
            continue
        reason = item.get("change_reason", item.get("reason"))
        if not isinstance(reason, str) or not reason.strip():
            continue

        raw_refs = item.get("evidence_ids", item.get("evidence_event_ids", ()))
        if isinstance(raw_refs, str):
            raw_refs = [raw_refs]
        if not isinstance(raw_refs, (list, tuple)):
            continue
        evidence_ids: list[str] = []
        for ref in raw_refs:
            text = str(ref).strip()
            if text in valid_refs and text not in evidence_ids:
                evidence_ids.append(text)
        if not evidence_ids:
            continue

        try:
            confidence = float(item.get("confidence", 0.7))
        except TypeError, ValueError:
            confidence = 0.7
        confidence = max(0.0, min(1.0, confidence))
        disputed = bool(
            item.get(
                "disputed", item.get("contested", item.get("controversial", False))
            )
        )

        key = (operation, target_ids, " ".join(content.split()))
        if key in seen:
            continue
        seen.add(key)
        proposals.append(
            MemoryChangeProposal(
                operation=operation,
                target_memory_ids=target_ids,
                proposed_content=content.strip(),
                change_reason=reason.strip(),
                evidence_ids=tuple(evidence_ids),
                confidence=confidence,
                disputed=disputed,
            )
        )
    return proposals
