"""Conservative consolidation prompt and structured-output validation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from brain.memory.dreaming.models import KnowledgeCandidate


class DreamingProposalError(ValueError):
    """Raised when the consolidation model output is unusable as a whole."""


def build_consolidation_prompt(snapshot: dict[str, Any]) -> str:
    """Build the low-creativity prompt for Replay + Knowledge consolidation."""
    events = snapshot.get("events", [])
    memories = snapshot.get("memories", [])
    event_lines = [
        f"- id={event.get('id')} | time={event.get('timestamp')} | "
        f"importance={event.get('importance')} | {event.get('content')}"
        for event in events
    ]
    memory_lines = [
        f"- {memory.get('content')}" for memory in memories if memory.get("content")
    ]
    events_block = "\n".join(event_lines) if event_lines else "(none)"
    memories_block = "\n".join(memory_lines) if memory_lines else "(none)"
    return (
        "You consolidate Ani's long-term memory during a private dreaming run.\n\n"
        "Read the new experience events and the existing long-term memories. "
        "Extract only stable Knowledge: facts, experiences, or settled "
        "understandings directly supported by the new events. Do NOT produce "
        "hypotheses, guesses, associations, or open questions in this stage.\n\n"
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
        "(0..1), topic, keywords. Do not add a type other than knowledge.\n\n"
        "Schema example:\n"
        '{"knowledge": [{"content": "User adopted a cat named Miso.", '
        '"evidence_event_ids": ["evt-1"], "confidence": 0.9, '
        '"topic": "pets", "keywords": ["cat", "Miso"]}]}\n\n'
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
) -> list[KnowledgeCandidate]:
    """Validate the model output and keep only evidence-backed Knowledge.

    Top-level shape errors fail the run (nothing advances). Individual items
    that are not Knowledge, have no content, cite no event, or cite an event
    that was not in the snapshot are dropped instead of being promoted.
    """
    obj = _load_json_object(raw)
    if "knowledge" not in obj:
        raise DreamingProposalError("missing 'knowledge' list")
    items = obj["knowledge"]
    if not isinstance(items, list):
        raise DreamingProposalError("'knowledge' must be a list")

    valid_ids = {str(event_id) for event_id in valid_event_ids}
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
        candidates.append(
            KnowledgeCandidate(
                content=content,
                evidence_event_ids=tuple(evidence_ids),
                confidence=confidence,
                topic=topic,
                keywords=_clean_keywords(item.get("keywords", ())),
            )
        )
    return candidates
