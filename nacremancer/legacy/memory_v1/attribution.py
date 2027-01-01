"""Explicit subject attribution shared by Memory and Dreaming.

The roles are deliberately separate and are never assumed to be identical:

- ``speaker``: who said or wrote the content.
- ``experiencer``: whose thought, feeling, or event it is.
- ``actor``: who performed an action.
- ``subject``: whose experience or state a memory/claim describes.

Quoted speech and first-person pronouns do not determine these roles on their
own; callers should pass explicit attribution when it is known. Unknown
attribution stays ``None`` instead of being silently assigned.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

SUBJECT_ANI = "ani"
SUBJECT_USER = "user"
KNOWN_SUBJECTS = (SUBJECT_ANI, SUBJECT_USER)

#: Confidence ceiling when a claim names a subject its evidence does not support.
UNKNOWN_ATTRIBUTION_CONFIDENCE_CAP = 0.3

_ALIASES = {
    "ani": SUBJECT_ANI,
    "subj_ani": SUBJECT_ANI,
    "assistant": SUBJECT_ANI,
    "ani herself": SUBJECT_ANI,
    "ani herself.": SUBJECT_ANI,
    "user": SUBJECT_USER,
    "subj_user": SUBJECT_USER,
    "the user": SUBJECT_USER,
    "human": SUBJECT_USER,
}

_UNKNOWN_VALUES = {
    "",
    "unknown",
    "uncertain",
    "unclear",
    "ambiguous",
    "none",
    "null",
    "n/a",
    "na",
    "?",
}


def normalize_attribution(value: Any) -> str | None:
    """Canonicalize an attribution role value, or ``None`` when unknown."""
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    text = " ".join(value.strip().lower().split())
    if text in _UNKNOWN_VALUES:
        return None
    return _ALIASES.get(text, text)


# Back-compatible alias for the most common field.
normalize_subject = normalize_attribution


def event_subject(event: Mapping[str, Any]) -> str | None:
    """Whose experience/state an experience event describes.

    An explicit ``subject`` wins. Only when it is absent do we fall back to
    ``experiencer`` (not ``speaker`` or ``actor``), because a recorded
    experience belongs to whoever experienced it.
    """
    subject = normalize_attribution(event.get("subject"))
    if subject is not None:
        return subject
    return normalize_attribution(event.get("experiencer"))


def memory_subject(memory: Mapping[str, Any]) -> str | None:
    """Explicit subject of a long-term memory row, if any."""
    return normalize_attribution(memory.get("subject"))


def collect_attribution_subjects(
    *,
    event_ids: Iterable[str] = (),
    events_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    memory_ids: Iterable[str] = (),
    memories_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> set[str]:
    """Known subjects supported by the cited snapshot items."""
    subjects: set[str] = set()
    if events_by_id is not None:
        for event_id in event_ids:
            event = events_by_id.get(str(event_id))
            if event is not None:
                subject = event_subject(event)
                if subject is not None:
                    subjects.add(subject)
    if memories_by_id is not None:
        for memory_id in memory_ids:
            memory = memories_by_id.get(str(memory_id))
            if memory is not None:
                subject = memory_subject(memory)
                if subject is not None:
                    subjects.add(subject)
    return subjects


def resolve_subject(
    declared: str | None,
    evidence_subjects: Iterable[str],
) -> tuple[str | None, str]:
    """Resolve a claimed subject against evidence-backed subjects.

    Returns ``(subject, status)`` where status is one of:

    - ``supported``: the declared subject is the only evidenced subject.
    - ``inferred``: no subject was declared and evidence agrees on one.
    - ``unsupported``: a subject was declared but evidence names none.
    - ``conflict``: the declared subject contradicts (or is mixed with)
      evidenced subjects.
    - ``ambiguous``: evidence names multiple subjects and none was declared.
    - ``unknown``: neither the claim nor the evidence names a subject.
    """
    declared_norm = normalize_attribution(declared)
    known = {
        subject
        for subject in (normalize_attribution(item) for item in evidence_subjects)
        if subject is not None
    }
    if declared_norm is not None:
        if not known:
            return None, "unsupported"
        if known == {declared_norm}:
            return declared_norm, "supported"
        return None, "conflict"
    if len(known) == 1:
        return next(iter(known)), "inferred"
    if len(known) > 1:
        return None, "ambiguous"
    return None, "unknown"


def format_attribution(
    item: Mapping[str, Any],
    *,
    keys: tuple[str, ...] = ("speaker", "experiencer", "actor", "subject"),
) -> str:
    """Render attribution metadata for a Dreaming prompt line."""
    parts = []
    for key in keys:
        value = normalize_attribution(item.get(key))
        parts.append(f"{key}={value or 'unknown'}")
    return " | ".join(parts)
