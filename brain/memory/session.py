"""Ephemeral working state for the active session (MEMORY.md §3.3, §9).

Working memory is the current topic, active project/task, unresolved question,
near-term plan, and relevant recent context. It is *not* the archive and not a
permanent fact store: rows are replaced, never appended to.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkingState:
    topic: str | None = None
    active_project: str | None = None
    unresolved_question: str | None = None
    near_term_plan: str | None = None
    recent_context: str | None = None
    updated_at: str | None = None

    def as_dict(self) -> dict:
        return {
            "topic": self.topic,
            "active_project": self.active_project,
            "unresolved_question": self.unresolved_question,
            "near_term_plan": self.near_term_plan,
            "recent_context": self.recent_context,
            "updated_at": self.updated_at,
        }
