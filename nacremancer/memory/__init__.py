"""Memory v2 public entry point.

The legacy ``Memory`` interface is kept for callers: ``remember`` writes a
fact node and ``recall`` searches fact/association nodes. Graph operations and
dreaming are exposed alongside it.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from .dream_client import build_dream_model
from .dreaming import (
    ActionResult,
    ChatDreamModel,
    DreamAction,
    DreamContext,
    Dreamer,
    build_dream_messages,
    build_dream_system_prompt,
    dream,
    dream_facts,
    evaluate_stop,
    execute_action,
    fact_seed_ids,
    inspect_node,
    parse_dream_action,
    search_nodes,
    seed_batches,
)
from .models import DreamState, Edge, Node, Topic
from .operations import attach_sources, create_association, revise_association
from .recall import recall as recall_nodes
from .remember import remember as remember_node
from .store import SQLite
from .topics import (
    TOPIC_CANDIDATE_LIMIT,
    assign_topic,
    find_similar_topics,
    get_or_create_topic,
    list_topics,
    topic_candidates_block,
)

__all__ = [
    "ActionResult",
    "DreamAction",
    "DreamContext",
    "DreamState",
    "Dreamer",
    "Edge",
    "Memory",
    "Node",
    "Topic",
    "ChatDreamModel",
    "SQLite",
    "attach_sources",
    "build_dream_messages",
    "build_dream_system_prompt",
    "build_dream_model",
    "create_association",
    "default_db_path",
    "dream",
    "dream_facts",
    "fact_seed_ids",
    "seed_batches",
    "evaluate_stop",
    "execute_action",
    "assign_topic",
    "find_similar_topics",
    "get_or_create_topic",
    "inspect_node",
    "list_topics",
    "parse_dream_action",
    "revise_association",
    "search_nodes",
    "topic_candidates_block",
]

# Legacy path kept only for callers that still import the constant. The active
# store is resolved per persona via :func:`default_db_path`.
DEFAULT_DB_PATH = Path("data") / "memory" / "ani_memory.sqlite3"


def default_db_path() -> Path:
    """The active persona's memory database path."""
    from nacremancer.persona import current_persona

    return current_persona().memory_db_path


class Memory:
    """Legacy-shaped facade over the v2 graph store."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        clock=datetime.now,
        read_only: bool = False,
    ) -> None:
        if path is None:
            path = default_db_path()
        self._store = SQLite(path, read_only=read_only)
        self._clock = clock

    @property
    def path(self) -> Path:
        return self._store.path

    def _now(self) -> str:
        return self._clock().astimezone(timezone.utc).isoformat()

    def remember(
        self,
        content: str,
        *,
        topic: str | None = None,
        keywords: Iterable[str] | str | None = (),
        with_whom: str | None = None,
        happened_at: str | None = None,
    ) -> str:
        return remember_node(
            self._store,
            content,
            topic=topic,
            keywords=keywords,
            with_whom=with_whom,
            happened_at=happened_at,
            now=self._now(),
        )

    def recall(
        self,
        query: str = "",
        *,
        limit: int = 5,
        with_whom: str | None = None,
        topic: str | None = None,
    ) -> list[Node]:
        return recall_nodes(
            self._store,
            query,
            limit=limit,
            with_whom=with_whom,
            topic=topic,
        )

    def list_topics(self, *, limit: int = TOPIC_CANDIDATE_LIMIT) -> list[Topic]:
        return list_topics(self._store, limit=limit)

    def get_topic(self, topic_id: str) -> Topic | None:
        return self._store.get_topic(topic_id)

    def assign_topic(
        self,
        topic: str | None,
        *,
        chat_fn=None,
        model: str = "",
    ) -> Topic | None:
        return assign_topic(self._store, topic, chat_fn=chat_fn, model=model)

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
