"""Typed records for the message archive (Phase 0).

Only the archive is modelled here. Derived memory records (memories,
memory_sources) arrive in later phases, so this stays deliberately small.
"""

from dataclasses import dataclass

# The single allowed vocabulary for message roles (MEMORY.md §4.2).
ROLES = ("user", "assistant", "system")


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
