"""Typed records for the memory system.

Phase 0 models the append-only archive. Later phases add derived memory
records (``memories`` / ``memory_sources``, MEMORY.md §4.2). Keep this module
free of I/O so records can be constructed and compared in tests.
"""

from dataclasses import dataclass

# The single allowed vocabulary for message roles (MEMORY.md §4.2).
ROLES = ("user", "assistant", "system")

# Memory kinds, confidence, and status vocabularies (MEMORY.md §4.2–§4.4).
MEMORY_KINDS = ("episode", "fact", "reflection", "open_loop")
CONFIDENCES = ("explicit", "observed", "inferred", "uncertain")
STATUSES = ("active", "superseded", "disputed", "archived")


@dataclass(frozen=True)
class SessionRecord:
    id: str
    started_at: str
    ended_at: str | None = None
    title: str | None = None


@dataclass(frozen=True)
class MessageRecord:
    id: str
    session_id: str
    role: str
    content: str
    created_at: str
    sequence: int

    def as_dict(self) -> dict:
        """The original ``{"role", "content"}`` shape used by the prompt."""
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class MemorySource:
    """One archived message that supports a derived memory (§4.2)."""

    message_id: str
    role_at_source: str
    evidence_note: str | None = None
    session_id: str = ""


@dataclass(frozen=True)
class MemoryCandidate:
    """A proposed derived memory, validated before it is appended (§5.3)."""

    kind: str
    content: str
    source_message_ids: tuple[str, ...] | list[str]
    source_memory_ids: tuple[str, ...] | list[str] = ()
    subject: str | None = None
    confidence: str = "explicit"
    status: str = "active"
    valid_from: str | None = None
    valid_until: str | None = None
    importance: int = 3
    evidence_note: str | None = None


@dataclass(frozen=True)
class MemoryRecord:
    """A stored derived memory row (§4.2)."""

    id: str
    kind: str
    content: str
    subject: str | None
    confidence: str
    status: str
    recorded_at: str
    valid_from: str | None
    valid_until: str | None
    importance: int
    last_recalled_at: str | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "content": self.content,
            "subject": self.subject,
            "confidence": self.confidence,
            "status": self.status,
            "recorded_at": self.recorded_at,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "importance": self.importance,
            "last_recalled_at": self.last_recalled_at,
        }


@dataclass(frozen=True)
class MemoryResult:
    """A retrieved memory plus the sources that justify it (§6.2, §9)."""

    memory: MemoryRecord
    sources: tuple[MemorySource, ...] = ()
    score: float = 0.0

    def as_dict(self) -> dict:
        return {
            "memory": self.memory.as_dict(),
            "sources": [
                {
                    "message_id": s.message_id,
                    "session_id": s.session_id,
                    "role_at_source": s.role_at_source,
                    "evidence_note": s.evidence_note,
                }
                for s in self.sources
            ],
            "score": self.score,
        }
