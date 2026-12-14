"""Opening prompt construction, shared by the runtime and prompt evaluation.

The opening turn is special: it is the only prompt with no assistant carrier,
so injected relationship context is skipped (``docs/KnownPitfalls`` #9). The
persona seed alone must keep the model from narrating a scene or inventing a
shared past (issue #33). Keeping the seed here means ``runtime/companion.py`` and
``scripts/eval_fresh_opening.py`` build the exact same bytes and measurements
describe the real prompt.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

PERSONA_PATH = Path(__file__).resolve().parent.parent / "persona" / "persona.md"


def load_persona(path: Path | str = PERSONA_PATH) -> str:
    """Read the character card used as ``messages[0]``."""
    return Path(path).read_text(encoding="utf-8")


def _build_previous_session(scene: str | None, summary: str | None) -> str:
    """Render how the last session ended, or ``""`` when nothing is known.

    The block is labelled as Ani's own memory so the model can use it without
    inventing a past (the persona's output contract allows exactly this).
    """
    scene = (scene or "").strip()
    summary = (summary or "").strip()
    if not scene and not summary:
        return ""

    lines = ["[Previous Session: how it ended]"]
    if scene:
        lines.append(f"Last scene: {scene}")
    if summary:
        lines.append(f"What happened: {summary}")
    lines.append(
        "This is your own memory of the last time the user was here. "
        "Treat it as true. Do not bring it up or narrate it unprompted, "
        "but answer directly from it if the user asks about last time; "
        "never invent anything beyond it."
    )
    return "\n".join(lines)


def build_opening_seed(
    persona: str,
    *,
    now: datetime,
    period: str,
    previous_scene: str | None = None,
    previous_summary: str | None = None,
) -> str:
    """Compose the opening seed: persona + runtime event + last-session memory.

    Passing no previous-scene/summary reproduces the original bytes exactly, so
    a fresh install and the cached prefix are unchanged.
    """
    seed = (
        persona
        + "\n\n[Runtime Event: USER_CONNECTED]\n"
        + f"It is now {now:%H:%M}, {period}.\n"
    )
    previous = _build_previous_session(previous_scene, previous_summary)
    if previous:
        seed += f"\n{previous}\n\n"
    return seed + "The user has connected. Initiate a natural conversation."
