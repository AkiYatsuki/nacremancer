"""The three graph write operations used by dreaming.

- ``create_association``: new association node + supporting edges.
- ``attach_sources``: add more supporting nodes to an association.
- ``revise_association``: update an association's content/confidence.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from datetime import datetime, timezone

from .models import Edge, Node
from .store import SQLite
from .topics import resolve_topic_for_store

VALID_RELATIONS = ("supports", "qualifies", "contradicts")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_confidence(confidence: float) -> float:
    value = float(confidence)
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return value


def _validate_sources(store: SQLite, source_ids: Iterable[str]) -> list[str]:
    unique = list(dict.fromkeys(source_ids))
    if not unique:
        raise ValueError("at least one source node is required")
    for source_id in unique:
        source = store.get_node(source_id)
        if source is None:
            raise ValueError(f"source node not found: {source_id}")
        if source.type == "imagination":
            raise ValueError(
                f"imagination node cannot be an association source: {source_id}"
            )
    return unique


def _reaches(store: SQLite, start_id: str, target_id: str) -> bool:
    """Whether ``target_id`` is reachable from ``start_id`` along edges."""
    stack = [start_id]
    seen = {start_id}
    while stack:
        current = stack.pop()
        if current == target_id:
            return True
        for edge in store.list_edges(source_id=current):
            if edge.target_id not in seen:
                seen.add(edge.target_id)
                stack.append(edge.target_id)
    return False


def create_association(
    store: SQLite,
    *,
    content: str,
    source_ids: Iterable[str],
    confidence: float,
    topic: str | None = None,
) -> str:
    """Create an association node and connect its source nodes."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("association content must be non-empty text")
    confidence = _validate_confidence(confidence)
    sources = _validate_sources(store, source_ids)

    assigned = resolve_topic_for_store(store, topic)
    node = Node(
        id=uuid.uuid4().hex,
        type="association",
        content=content.strip(),
        topic_id=assigned.id if assigned is not None else None,
        confidence=confidence,
        created_at=_now(),
    )
    store.insert_node(node)
    for source_id in sources:
        store.insert_edge(
            Edge(
                source_id=source_id,
                target_id=node.id,
                kind="supports",
                created_at=node.created_at,
            )
        )
    return node.id


def attach_sources(
    store: SQLite,
    *,
    association_id: str,
    source_ids: Iterable[str],
    relation: str = "supports",
) -> int:
    """Attach additional sources to an existing association.

    ``relation`` is ``supports``, ``qualifies``, or ``contradicts``. Returns
    the number of newly created edges; duplicates are ignored.
    """
    if relation not in VALID_RELATIONS:
        raise ValueError(
            f"invalid relation: {relation!r}; allowed: {list(VALID_RELATIONS)}"
        )
    association = store.get_node(association_id)
    if association is None:
        raise ValueError(f"association node not found: {association_id}")
    if association.type != "association":
        raise ValueError(f"node is not an association: {association_id}")
    sources = _validate_sources(store, source_ids)
    for source_id in sources:
        if source_id == association_id:
            raise ValueError("an association cannot support itself")
        if _reaches(store, association_id, source_id):
            raise ValueError(
                f"edge would create a cycle: {source_id} -> {association_id}"
            )

    created_at = _now()
    added = 0
    for source_id in sources:
        if store.insert_edge(
            Edge(
                source_id=source_id,
                target_id=association_id,
                kind=relation,
                created_at=created_at,
            )
        ):
            added += 1
    return added


def revise_association(
    store: SQLite,
    *,
    association_id: str,
    content: str | None = None,
    confidence: float | None = None,
) -> Node:
    """Revise an association's content and/or confidence in place.

    A confidence-only revision is allowed so new evidence can lower or raise
    confidence without rewriting the existing judgement.
    """
    association = store.get_node(association_id)
    if association is None:
        raise ValueError(f"association node not found: {association_id}")
    if association.type != "association":
        raise ValueError(f"node is not an association: {association_id}")
    if content is None and confidence is None:
        raise ValueError("revise_association needs content or confidence")
    new_content = association.content
    if content is not None:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("association content must be non-empty text")
        new_content = content.strip()
    new_confidence = (
        _validate_confidence(confidence)
        if confidence is not None
        else association.confidence
    )
    updated = store.update_node(
        association_id,
        content=new_content,
        confidence=new_confidence,
        updated_at=_now(),
    )
    assert updated is not None
    return updated
