"""Data records for memory v2.

Two layers share one node type:

- ``fact``: raw session-level memories written by ``remember``.
- ``association``: summaries created by dreaming that link source nodes.
- ``imagination``: speculative nodes, kept out of passive recall.
"""

from dataclasses import dataclass, field
from typing import Literal

NodeType = Literal["fact", "association", "imagination"]
Relation = Literal["supports", "qualifies", "contradicts"]


@dataclass(frozen=True)
class Node:
    """One node in the memory graph."""

    id: str
    type: NodeType
    content: str
    created_at: str
    topic: str | None = None
    keywords: tuple[str, ...] = ()
    with_whom: str | None = None
    happened_at: str | None = None
    confidence: float | None = None
    updated_at: str | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "content": self.content,
            "topic": self.topic,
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
