"""Dreaming -> Relationship Update Proposal generation (issue #61).

This module is inside the Memory boundary, so it must NOT import the
``relationship`` package or touch its store. It only produces neutral,
JSON-friendly :class:`RelationshipUpdateProposal` records carrying evidence
IDs; delivery/validation/commit happens in the independent Relationship
Runtime through its existing proposal contract.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from brain.memory.dreaming.consolidation import (
    DreamingProposalError,
    _bounded_lines,
    _load_json_object,
)

#: Controlled by the Dreaming caller; the model can never claim human
#: explicit confirmation through a Dreaming proposal.
DREAMING_PROPOSAL_SOURCE = "model_proposal"


def _string_list(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return ()
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


def build_relationship_proposal_prompt(
    snapshot: dict[str, Any],
    relationship_context: list[dict[str, Any]],
) -> str:
    """Build the low-creativity prompt for relationship update proposals."""
    events = snapshot.get("events", [])
    memories = snapshot.get("memories", [])
    event_lines = [
        f"- id={event.get('id')} | time={event.get('timestamp')} | "
        f"{event.get('content')}"
        for event in events
    ]
    memory_lines = [
        f"- id={memory.get('id')} | {memory.get('content')}"
        for memory in memories
        if memory.get("content")
    ]
    relationship_lines = []
    for item in relationship_context:
        section = [
            f"- target_subject_id={item.get('target_subject_id')}",
            f"  owner_id={item.get('owner_id')}",
        ]
        if item.get("subjective_state"):
            section.append(f"  subjective_state={item['subjective_state']}")
        if item.get("assessments"):
            section.append(f"  assessments={item['assessments']}")
        if item.get("other_attitude_estimate") is not None:
            section.append(
                f"  other_attitude_estimate={item['other_attitude_estimate']}"
            )
        relationship_lines.append("\n".join(section))

    events_block = _bounded_lines(event_lines, 900, label="events")
    memories_block = _bounded_lines(memory_lines, 1200, label="memories")
    relationship_block = (
        "\n".join(relationship_lines) if relationship_lines else "(none)"
    )
    return (
        "You review Ani's relationship state during a private dreaming run.\n\n"
        "Using the new experience events, existing memories, and the current "
        "relationship state, propose only evidence-backed relationship updates.\n\n"
        "Strict rules:\n"
        '- Output ONLY JSON: {"relationship_proposals": [ ... ]}.\n'
        "- Each proposal targets an existing target_subject_id from the "
        "relationship context. Never invent a subject.\n"
        "- Report observations (new relationship observations), change_reasons "
        "(possible causes of relationship change), and revisions (corrections "
        "to existing relationship understanding).\n"
        "- Every proposal MUST cite evidence_ids from the NEW experience events "
        "and/or existing memory ids. Never invent ids.\n"
        "- You may include dimension_updates (familiarity, affinity, trust, "
        "comfort), relationship_assessments, and other_attitude_estimate in "
        "the same shape the Relationship Runtime validates; include confidence "
        "(0..1) on updates. Do not claim explicit human confirmation.\n"
        '- Do NOT decide the final relationship state; the Relationship Runtime '
        "validates and commits or rejects it independently.\n"
        "- Do NOT write relationship changes into Memory.\n"
        '- If nothing is supported, return {"relationship_proposals": []}.\n\n'
        "Schema example:\n"
        '{"relationship_proposals": [{"target_subject_id": "subj_user", '
        '"observations": ["User shared plans for the weekend."], '
        '"change_reasons": ["More consistent interaction."], '
        '"revisions": ["Earlier distance was situational, not disinterest."], '
        '"dimension_updates": {"familiarity": {"value": 0.6, '
        '"confidence": 0.7, "evidence_ids": ["evt-1"]}}, '
        '"relationship_assessments": [], '
        '"other_attitude_estimate": null, '
        '"evidence_ids": ["evt-1"], '
        '"reason": "weekend planning shows growing familiarity"}]}\n\n'
        f"New experience events:\n{events_block}\n\n"
        f"Existing long-term memories:\n{memories_block}\n\n"
        f"Current relationship context:\n{relationship_block}\n\n"
        "JSON:"
    )


def parse_relationship_update_proposals(
    raw: str | dict[str, Any],
    *,
    valid_event_ids: Iterable[str],
    valid_memory_ids: Iterable[str] = (),
    valid_target_ids: Iterable[str],
) -> list:
    """Parse relationship proposals; malformed/untraceable items are dropped."""
    from brain.memory.dreaming.models import RelationshipUpdateProposal

    obj = _load_json_object(raw)
    if "relationship_proposals" not in obj:
        raise DreamingProposalError("missing 'relationship_proposals' list")
    items = obj["relationship_proposals"]
    if not isinstance(items, list):
        raise DreamingProposalError("'relationship_proposals' must be a list")

    valid_refs = {str(item) for item in valid_event_ids}
    valid_refs |= {str(item) for item in valid_memory_ids}
    valid_targets = {str(item) for item in valid_target_ids}

    proposals: list[RelationshipUpdateProposal] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        target = item.get("target_subject_id")
        if not isinstance(target, str) or target not in valid_targets:
            continue

        observations = _string_list(item.get("observations", ()))
        change_reasons = _string_list(item.get("change_reasons", ()))
        revisions = _string_list(item.get("revisions", ()))

        raw_refs = item.get("evidence_ids", ())
        if isinstance(raw_refs, str):
            raw_refs = [raw_refs]
        if not isinstance(raw_refs, (list, tuple)):
            continue
        evidence_ids: list[str] = []
        for ref in raw_refs:
            if not isinstance(ref, str):
                continue
            text = ref.strip()
            if text in valid_refs and text not in evidence_ids:
                evidence_ids.append(text)
        if not evidence_ids:
            continue

        dimension_updates = item.get("dimension_updates", {})
        if not isinstance(dimension_updates, dict):
            continue
        assessments = item.get("relationship_assessments", [])
        if not isinstance(assessments, list):
            continue
        attitude = item.get("other_attitude_estimate")
        if attitude is not None and not isinstance(attitude, dict):
            continue
        reason = item.get("reason")
        if reason is not None and not isinstance(reason, str):
            continue
        if not (observations or change_reasons or revisions or reason):
            continue

        # ``source`` is controlled by the runtime, never invented by the model.
        proposals.append(
            RelationshipUpdateProposal(
                target_subject_id=target,
                observations=observations,
                change_reasons=change_reasons,
                revisions=revisions,
                dimension_updates=dict(dimension_updates),
                relationship_assessments=list(assessments),
                other_attitude_estimate=dict(attitude) if attitude else None,
                evidence_ids=tuple(evidence_ids),
                reason=reason.strip() if isinstance(reason, str) and reason.strip() else None,
                source=DREAMING_PROPOSAL_SOURCE,
            )
        )
    return proposals
