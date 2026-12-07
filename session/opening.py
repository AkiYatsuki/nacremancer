"""Opening prompt construction, shared by the runtime and prompt evaluation.

The opening turn is special: it is the only prompt with no assistant carrier,
so injected relationship context is skipped (``docs/KnownPitfalls`` #9). The
persona seed alone must keep the model from narrating a scene or inventing a
shared past (issue #33). Keeping the seed here means ``chat.py`` and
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


def build_opening_seed(persona: str, *, now: datetime, period: str) -> str:
    """Compose the opening seed: persona + the ``USER_CONNECTED`` event."""
    return (
        persona
        + "\n\n[Runtime Event: USER_CONNECTED]\n"
        + f"It is now {now:%H:%M}, {period}.\n"
        "The user has connected. "
        "Initiate a natural conversation."
    )
