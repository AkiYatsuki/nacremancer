"""Keyword retrieval over derived memories (MEMORY.md §6.1–§6.2).

SQLite FTS5 only: no embeddings are required. Results carry their source
metadata so recall can be traced back to archived messages. The index is kept
in sync by triggers in :mod:`brain.memory.store` and can be rebuilt from the
stored memories at any time.
"""

import re

from brain.memory.models import MemoryResult
from brain.memory.store import Store

_WORD = re.compile(r"\w+", re.UNICODE)


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 OR-query.

    Each word is quoted so punctuation cannot be parsed as FTS5 syntax; OR
    keeps recall broad, and ``bm25`` still ranks the best match first.
    """
    words = _WORD.findall(query or "")
    return " OR ".join(f'"{word}"' for word in words)


def rebuild_index(store: Store) -> None:
    """Rebuild the keyword index from the stored memory rows."""
    store.rebuild_memory_fts()


def recall(
    store: Store,
    query: str,
    limit: int = 5,
    *,
    now: str | None = None,
) -> list[MemoryResult]:
    """Return keyword-ranked memories with their sources (§6.2)."""
    if limit <= 0:
        return []
    match = _fts_query(query)
    if not match:
        return []

    results = [
        MemoryResult(
            memory=memory,
            sources=tuple(store.get_memory_sources(memory.id)),
            # bm25() is lower-is-better and negative; expose higher-is-better.
            score=-rank,
        )
        for memory, rank in store.search_memory_fts(match, limit)
    ]

    if now is not None:
        for result in results:
            store.touch_recalled(result.memory.id, now)
    return results
