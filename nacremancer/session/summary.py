"""Summarize a finished session into one memory the persona can recall later.

The summary is stored by the runtime (``nacremancer/session/continuity.py``) as a memory entry; this
module only builds the prompt and parses the reply, so it stays free of memory
or storage imports (data flows ``session -> memory``, see ``SESSION.md``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ollama import chat

from nacremancer.config import LLM
from nacremancer.persona import current_name


def _speaker_labels(agent_name: str | None = None) -> dict[str, str]:
    return {"user": "User", "assistant": agent_name or current_name()}

# Keep the prompt within the small chat model's window. The tail is the most
# useful part: it holds the end of the session the next opening resumes from.
MAX_TRANSCRIPT_CHARS = 6000

_PREFIXES = ("Memory:", "Summary:", "memory:", "summary:")


def _render_transcript(
    transcript: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = MAX_TRANSCRIPT_CHARS,
    agent_name: str | None = None,
) -> str:
    speakers = _speaker_labels(agent_name)
    lines: list[str] = []
    for turn in transcript:
        text = str(turn.get("content", "")).strip()
        if not text:
            continue
        role = str(turn.get("role", "")).strip().lower()
        lines.append(f"{speakers.get(role, role.title() or '?')}: {text}")

    rendered = "\n".join(lines)
    if max_chars > 0 and len(rendered) > max_chars:
        rendered = rendered[-max_chars:]
        # Do not start the prompt in the middle of a line.
        newline = rendered.find("\n")
        if newline != -1:
            rendered = rendered[newline + 1 :]
    return rendered


def build_summary_prompt(
    transcript: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = MAX_TRANSCRIPT_CHARS,
    agent_name: str | None = None,
) -> str:
    """Build the persona-free prompt that asks for a session summary."""
    agent = agent_name or current_name()
    dialogue = (
        _render_transcript(transcript, max_chars=max_chars, agent_name=agent)
        or "(empty)"
    )
    return (
        f"You are closing a conversation between {agent} (a companion) and the user.\n"
        f"Write a compact memory of this session in 2-3 sentences, as {agent} would "
        "recall it later.\n"
        "Name the concrete topics, events, plans, or promises they discussed "
        "(not just moods), and how the session ended.\n"
        "Use only facts from the transcript. Do not invent anything.\n"
        "Output plain text only, with no label or quotes.\n\n"
        f"Transcript:\n{dialogue}\n\n"
        "Memory:"
    )


def parse_summary(raw: str | None) -> str | None:
    """Return the cleaned summary text, or ``None`` when the model abstained."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    for prefix in _PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
            break
    text = text.strip().strip('"').strip()
    return text or None


def summarize_session(
    transcript: Sequence[Mapping[str, Any]],
    *,
    model: str = LLM,
    chat_fn=chat,
    max_chars: int = MAX_TRANSCRIPT_CHARS,
) -> str | None:
    """Summarize ``transcript`` with one model call; ``None`` on any failure.

    Summarization is best-effort: a missing model or an empty transcript must
    never stop the runtime from closing the session.
    """
    if not _render_transcript(transcript, max_chars=max_chars):
        return None
    try:
        response = chat_fn(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": build_summary_prompt(transcript, max_chars=max_chars),
                }
            ],
            options={"temperature": 0.2, "num_predict": 200},
        )
        return parse_summary(response.message.content)
    except Exception:  # summarization is best-effort
        return None
