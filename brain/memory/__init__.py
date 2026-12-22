"""Memory v2 public entry point.

The legacy ``Memory`` interface is kept for callers: ``remember`` writes a
fact node and ``recall`` searches fact/association nodes. Graph operations and
dreaming are exposed alongside it.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from .dreaming import (
    ActionResult,
    DreamAction,
    DreamContext,
    Dreamer,
    OllamaDreamModel,
    build_dream_messages,
    build_dream_system_prompt,
    dream,
    evaluate_stop,
    execute_action,
    inspect_node,
    parse_dream_action,
    search_nodes,
)
from .models import DreamState, Edge, Node
from .operations import attach_sources, create_association, revise_association
from .recall import recall as recall_nodes
from .remember import remember as remember_node
from .store import SQLite

__all__ = [
    "ActionResult",
    "DreamAction",
    "DreamContext",
    "DreamState",
    "Dreamer",
    "Edge",
    "Memory",
    "Node",
    "OllamaDreamModel",
    "SQLite",
    "attach_sources",
    "build_dream_messages",
    "build_dream_system_prompt",
    "create_association",
    "dream",
    "evaluate_stop",
    "execute_action",
    "inspect_node",
    "parse_dream_action",
    "revise_association",
    "search_nodes",
]

DEFAULT_DB_PATH = Path("data") / "memory" / "ani_memory.sqlite3"


class Memory:
    """Legacy-shaped facade over the v2 graph store."""

    def __init__(
        self,
        path: str | Path = DEFAULT_DB_PATH,
        *,
        clock=datetime.now,
        read_only: bool = False,
    ) -> None:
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

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
