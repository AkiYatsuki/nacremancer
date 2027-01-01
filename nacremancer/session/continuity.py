"""Session continuity: carry the last scene and a summary across sessions.

Continuity entries live in memory under these topics. Writing one per session
is append-only; recall picks the latest by ``happened_at``. This module is the
single place that touches those topics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from nacremancer.session.session import Session
from nacremancer.session.summary import summarize_session

logger = logging.getLogger(__name__)

SESSION_SCENE_TOPIC = "session_scene"
SESSION_SUMMARY_TOPIC = "session_summary"


@dataclass(frozen=True)
class PreviousSession:
    scene: str | None
    summary: str | None


def _recall_topic(memory, topic: str, *, with_whom: str) -> str | None:
    """Latest continuity entry for ``topic``, or ``None`` when there is none."""
    if memory is None:
        return None
    try:
        entries = memory.recall("", limit=1, with_whom=with_whom, topic=topic)
    except Exception:  # continuity is best-effort
        logger.debug("session continuity recall failed", exc_info=True)
        return None
    if not entries:
        return None
    text = entries[0].content.strip()
    return text or None


def load(memory, *, with_whom: str) -> PreviousSession:
    """Read the last scene and summary written by a previous session."""
    return PreviousSession(
        scene=_recall_topic(memory, SESSION_SCENE_TOPIC, with_whom=with_whom),
        summary=_recall_topic(memory, SESSION_SUMMARY_TOPIC, with_whom=with_whom),
    )


def save(memory, session: Session, *, with_whom: str) -> None:
    """Persist the last scene and a summary for the next session's opening."""
    if memory is None:
        logger.info("continuity | skipped (memory unavailable)")
        return
    if session.turns == 0:
        logger.info("continuity | skipped (no user turns)")
        return

    scene = (session.scene().description or "").strip()
    if scene:
        try:
            memory.remember(
                scene,
                topic=SESSION_SCENE_TOPIC,
                keywords=("scene",),
                with_whom=with_whom,
            )
            logger.info("continuity | saved scene | %s", scene)
        except Exception:  # continuity is best-effort
            logger.debug("last scene write failed", exc_info=True)

    # Drop the persona/runtime seed: only the real dialogue is summarized.
    summary = summarize_session(session.transcript[1:])
    if summary:
        try:
            memory.remember(
                summary,
                topic=SESSION_SUMMARY_TOPIC,
                keywords=("session", "summary"),
                with_whom=with_whom,
            )
            logger.info("continuity | saved summary | %s", summary)
        except Exception:  # continuity is best-effort
            logger.debug("session summary write failed", exc_info=True)
    else:
        logger.info("continuity | summary skipped (empty)")
