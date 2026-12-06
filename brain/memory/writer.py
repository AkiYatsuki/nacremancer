"""Candidate validation and append for derived memories (MEMORY.md §5).

Persistence is append-only: a candidate is validated against the archive,
then written together with its ``memory_sources``. Nothing here mutates or
deletes an existing memory row.
"""

import uuid

from brain.memory.models import (
    CONFIDENCES,
    MEMORY_KINDS,
    STATUSES,
    MemoryCandidate,
    MemoryRecord,
    MemorySource,
)
from brain.memory.store import Store


class InvalidMemoryCandidate(ValueError):
    """A candidate failed provenance or vocabulary validation (§4.4, §5.3)."""


def _dedupe(ids) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for message_id in ids:
        if message_id not in seen:
            seen.add(message_id)
            ordered.append(message_id)
    return ordered


def validate_candidate(store: Store, candidate: MemoryCandidate) -> list[MemorySource]:
    """Return source records, or raise ``InvalidMemoryCandidate``.

    Every derived memory must cite at least one *existing* archive message
    (§4.4). Kinds, confidence, status, and importance are restricted to the
    documented vocabularies.
    """
    if candidate.kind not in MEMORY_KINDS:
        raise InvalidMemoryCandidate(
            f"invalid kind {candidate.kind!r}; expected one of {MEMORY_KINDS}"
        )
    if candidate.confidence not in CONFIDENCES:
        raise InvalidMemoryCandidate(
            f"invalid confidence {candidate.confidence!r}; "
            f"expected one of {CONFIDENCES}"
        )
    if candidate.status not in STATUSES:
        raise InvalidMemoryCandidate(
            f"invalid status {candidate.status!r}; expected one of {STATUSES}"
        )
    if not isinstance(candidate.content, str) or not candidate.content.strip():
        raise InvalidMemoryCandidate("memory content must be non-empty text")
    if not isinstance(candidate.importance, int) or not 1 <= candidate.importance <= 5:
        raise InvalidMemoryCandidate("importance must be an integer in 1..5")

    raw_ids = candidate.source_message_ids
    if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
        raise InvalidMemoryCandidate(
            "every derived memory must cite at least one source message"
        )

    sources: list[MemorySource] = []
    for message_id in _dedupe(raw_ids):
        message = store.get_message(message_id)
        if message is None:
            raise InvalidMemoryCandidate(f"unknown source message {message_id!r}")
        sources.append(
            MemorySource(
                message_id=message.id,
                role_at_source=message.role,
                evidence_note=candidate.evidence_note,
                session_id=message.session_id,
            )
        )
    return sources


def validate_reflection_links(
    store: Store, candidate: MemoryCandidate
) -> list[tuple[str, str]]:
    """Reflections must cite at least two *existing episode* memories (§3.2)."""
    if candidate.kind != "reflection":
        return []
    linked_ids = _dedupe(candidate.source_memory_ids)
    if len(linked_ids) < 2:
        raise InvalidMemoryCandidate(
            "a reflection must cite at least two source episodes"
        )
    links: list[tuple[str, str]] = []
    for memory_id in linked_ids:
        record = store.get_memory(memory_id)
        if record is None:
            raise InvalidMemoryCandidate(f"unknown source memory {memory_id!r}")
        if record.kind != "episode":
            raise InvalidMemoryCandidate(
                f"reflection source {memory_id!r} is {record.kind!r}, not an episode"
            )
        links.append((memory_id, "supports"))
    return links


def append_memory(
    store: Store,
    candidate: MemoryCandidate,
    recorded_at: str,
    *,
    memory_id: str | None = None,
) -> str:
    """Validate ``candidate``, append it with provenance, return its id."""
    sources = validate_candidate(store, candidate)
    links = validate_reflection_links(store, candidate)

    # Explicit duplicate policy (§4.5): an active fact with the same subject,
    # confidence, and normalized content is the same fact. A later statement
    # *confirms* it, so keep the existing row and append the new provenance
    # instead of dropping it. Conflicting facts are NOT merged.
    if candidate.kind == "fact":
        duplicate = store.find_duplicate_fact(
            candidate.subject, candidate.confidence, candidate.content
        )
        if duplicate is not None:
            store.add_memory_sources(duplicate.id, sources)
            return duplicate.id

    record = MemoryRecord(
        id=memory_id or uuid.uuid4().hex,
        kind=candidate.kind,
        content=candidate.content.strip(),
        subject=candidate.subject,
        confidence=candidate.confidence,
        status=candidate.status,
        recorded_at=recorded_at,
        valid_from=candidate.valid_from,
        valid_until=candidate.valid_until,
        importance=candidate.importance,
        last_recalled_at=None,
    )
    store.insert_memory(record, sources, links)
    return record.id


def supersede(store: Store, old_id: str, new_id: str) -> None:
    """Mark ``old_id`` superseded by ``new_id`` without deleting or rewriting."""
    if old_id == new_id:
        raise ValueError("a memory cannot supersede itself")
    old = store.get_memory(old_id)
    if old is None:
        raise ValueError(f"unknown memory {old_id!r}")
    new = store.get_memory(new_id)
    if new is None:
        raise ValueError(f"unknown memory {new_id!r}")
    store.mark_superseded(old_id, valid_until=new.valid_from)
