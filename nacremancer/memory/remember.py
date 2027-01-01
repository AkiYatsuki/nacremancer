"""Writing fact nodes."""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from datetime import datetime, timezone

from .models import Node
from .store import SQLite
from .topics import resolve_topic_for_store


def _clean_keywords(keywords: Iterable[str] | str | None) -> tuple[str, ...]:
    if not keywords:
        return ()
    if isinstance(keywords, str):
        keywords = keywords.split()
    cleaned: list[str] = []
    for keyword in keywords:
        text = str(keyword).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


def remember(
    store: SQLite,
    content: str,
    *,
    topic: str | None = None,
    keywords: Iterable[str] | str | None = (),
    with_whom: str | None = None,
    happened_at: str | None = None,
    now: str | None = None,
) -> str:
    """Write one raw fact node and return its id."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("memory content must be non-empty text")
    created_at = now or datetime.now(timezone.utc).isoformat()
    assigned = resolve_topic_for_store(store, topic)
    node = Node(
        id=uuid.uuid4().hex,
        type="fact",
        content=content.strip(),
        topic_id=assigned.id if assigned is not None else None,
        keywords=_clean_keywords(keywords),
        with_whom=with_whom.strip() if with_whom else None,
        happened_at=happened_at or created_at,
        created_at=created_at,
    )
    store.insert_node(node)
    return node.id
