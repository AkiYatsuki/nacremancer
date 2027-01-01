"""Data records for memory v2.

Two layers share one node type:

- ``fact``: raw session-level memories written by ``remember``.
- ``association``: summaries created by dreaming that link source nodes.
- ``imagination``: speculative nodes, kept out of passive recall.

Topics live in their own SQL registry; a Node only stores ``topic_id``. The
``topic`` field is a read-only hydration from that registry when a store query
joins it, never a separate source of truth.
"""

from dataclasses import dataclass, field
from typing import Literal

NodeType = Literal["fact", "association", "imagination"]
Relation = Literal["supports", "qualifies", "contradicts"]


@dataclass(frozen=True)
class Topic:
    """One row in the topic registry (navigation label, not a graph node)."""

    id: str
    name: str
    emoji: str | None
    normalized: str

    @property
    def display(self) -> str:
        """Presentation label: ``emoji + name`` or just ``name``."""
        return f"{self.emoji} {self.name}" if self.emoji else self.name

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "emoji": self.emoji,
            "normalized": self.normalized,
            "display": self.display,
        }


@dataclass(frozen=True)
class Node:
    """One node in the memory graph."""

    id: str
    type: NodeType
    content: str
    created_at: str
    topic_id: str | None = None
    # Hydrated read-only from the topics table by store queries; never written.
    topic: Topic | None = None
    keywords: tuple[str, ...] = ()
    with_whom: str | None = None
    happened_at: str | None = None
    confidence: float | None = None
    updated_at: str | None = None

    @property
    def topic_name(self) -> str | None:
        """Display name from the hydrated Topic, or ``None`` when untopiced."""
        return self.topic.name if self.topic else None

    @property
    def topic_emoji(self) -> str | None:
        """Emoji from the hydrated Topic, or ``None`` when absent."""
        return self.topic.emoji if self.topic else None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "content": self.content,
            "topic_id": self.topic_id,
            "topic": self.topic.as_dict() if self.topic else None,
            "keywords": list(self.keywords),
            "with_whom": self.with_whom,
            "happened_at": self.happened_at,
            "created_at": self.created_at,
            "confidence": self.confidence,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class Edge:
    """A directed edge ``source_id -> target_id`` supporting the target."""

    source_id: str
    target_id: str
    kind: Relation = "supports"
    created_at: str = ""

    def as_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "kind": self.kind,
            "created_at": self.created_at,
        }


@dataclass
class DreamState:
    """Ephemeral state of one dream run."""

    seed_ids: list[str] = field(default_factory=list)
    step_count: int = 0
    model_calls: int = 0
    created_nodes: list[str] = field(default_factory=list)
    created_edges: int = 0
    revised_nodes: list[str] = field(default_factory=list)
    discovered_nodes: set[str] = field(default_factory=set)
    inspected_nodes: set[str] = field(default_factory=set)
    no_progress_count: int = 0
    stop_reason: str | None = None

    def stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason
