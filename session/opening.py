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

PERSONA_DIR = Path(__file__).resolve().parent.parent / "persona"
ANI_CORE_PATH = PERSONA_DIR / "ani-core.md"
CHAT_MODE_PATH = PERSONA_DIR / "chat-mode.md"
DREAM_MODE_PATH = PERSONA_DIR / "dream-mode.md"


def _read_persona_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def load_persona(path: Path | str | None = None) -> str:
    """Read the conversation character card used as ``messages[0]``.

    The card is composed from shared Ani Core identity plus the chat-only
    output contract. Dreaming loads the same Ani Core with Dream Mode instead.
    """
    if path is not None:
        return Path(path).read_text(encoding="utf-8")
    parts = [
        _read_persona_file(ANI_CORE_PATH),
        _read_persona_file(CHAT_MODE_PATH),
    ]
    return "\n\n".join(part for part in parts if part) + "\n"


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


def format_runtime_time(now: datetime, period: str) -> str:
    """One-line wall-clock statement shared by the seed and per-turn refresh."""
    return f"It is now {now:%H:%M}, {period}."


def _latest_user_index(messages: list[dict]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            return index
    return None


def _latest_assistant_index(messages: list[dict]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            return index
    return None


def inject_current_time(
    messages: list[dict],
    *,
    now: datetime,
    period: str,
) -> list[dict]:
    """Attach the current wall-clock time to the volatile tail.

    The opening seed carries the time once, but it sits at the top of a growing
    context and goes stale in a long session. Putting a fresh block on the
    latest assistant turn (immediately before the current user message) keeps
    "what time is it now" accurate without touching ``messages[0]``.
    """
    output = [dict(message) for message in messages]
    user_index = _latest_user_index(output)
    carrier = _latest_assistant_index(output)
    if carrier is None or user_index is None or carrier > user_index:
        return output

    payload = f"<current_time>\n{format_runtime_time(now, period)}\n</current_time>"
    prior = output[carrier].get("content")
    output[carrier]["content"] = (
        f"{prior}\n\n{payload}" if isinstance(prior, str) and prior else payload
    )
    return output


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
        + f"{format_runtime_time(now, period)}\n"
    )
    previous = _build_previous_session(previous_scene, previous_summary)
    if previous:
        seed += f"\n{previous}\n\n"
    return seed + "The user has connected. Initiate a natural conversation."
