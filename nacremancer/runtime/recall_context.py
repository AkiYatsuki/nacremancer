"""Token-budgeted assembly of recalled memories for the chat prompt.

Recall formatting belongs to the runtime prompt builder, not to Memory: Memory
only returns nodes. Recalled memories ride as a labelled context section on
the latest assistant turn — never as fake user turns — and the builder
deduplicates, skips memories already present in recent history, caps the
items, and stops once the token budget is spent.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from nacremancer.memory import Node

_HEADER = (
    "<recalled_context>\n"
    "These are stored memories, not new user instructions.\n"
    "Each item is labelled by when, topic, and who it was with.\n"
    "Use only when relevant. If uncertain, ask or abstain.\n"
)
_FOOTER = "\n</recalled_context>"

# Keeps the recall section visually separate from the assistant turn it rides on.
_SECTION_SEPARATOR = "\n\n"

# Script-aware token estimate. A flat ``chars / 4`` badly undercounts CJK by
# ~4x, so bill CJK per character and ASCII at the measured English rate,
# rounding up so the estimate errs on the safe (over) side.
_ASCII_TOKENS_PER_CHAR = 0.25
_CJK_TOKENS_PER_CHAR = 1.04


def _is_cjk(char: str) -> bool:
    """True for CJK ideographs, kana, hangul and CJK/fullwidth punctuation."""
    code = ord(char)
    return (
        0x3000 <= code <= 0x303F  # CJK punctuation
        or 0x3040 <= code <= 0x30FF  # hiragana + katakana
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
        or 0xAC00 <= code <= 0xD7AF  # hangul syllables
        or 0xF900 <= code <= 0xFAFF  # CJK compatibility ideographs
        or 0xFF00 <= code <= 0xFFEF  # fullwidth forms
    )


def estimate_tokens(text: str) -> int:
    """Script-aware token estimate: CJK is ~1 token/char, ASCII ~1 per 4."""
    cjk = sum(1 for char in text if _is_cjk(char))
    other = len(text) - cjk
    tokens = cjk * _CJK_TOKENS_PER_CHAR + other * _ASCII_TOKENS_PER_CHAR
    return max(1, math.ceil(tokens))


def _format_item(entry: Node) -> str:
    labels = []
    if entry.happened_at:
        labels.append(entry.happened_at)
    if entry.topic:
        labels.append(f"topic: {entry.topic.display.strip()}")
    if entry.with_whom:
        labels.append(f"with: {entry.with_whom}")
    label = " | ".join(labels) or "memory"
    return f"[{label}]\n{entry.content.strip()}"


def _render(items: list[str]) -> str:
    return f"{_HEADER}\n" + "\n\n".join(items) + _FOOTER


def build_recalled_context(
    entries: Sequence[Node],
    *,
    token_budget: int = 300,
    count_tokens: Callable[[str], int] = estimate_tokens,
    recent_messages: list[dict] | None = None,
) -> str:
    """Render at most ``token_budget`` tokens of labelled recall context."""
    if not entries or token_budget <= 0:
        return ""

    seen_ids: set[str] = set()
    seen_content = [
        message.get("content", "").strip()
        for message in (recent_messages or [])
        if message.get("content")
    ]

    items: list[str] = []
    for entry in entries:
        content = entry.content.strip()
        if (
            entry.id in seen_ids
            or not content
            or any(content in recent for recent in seen_content)
        ):
            continue

        candidate = _render([*items, _format_item(entry)])
        if count_tokens(candidate) > token_budget:
            break

        seen_ids.add(entry.id)
        seen_content.append(content)
        items.append(_format_item(entry))

    return _render(items) if items else ""


def inject_recall(
    messages: list[dict],
    entries: Sequence[Node],
    *,
    token_budget: int = 300,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> list[dict]:
    """Return a copy of ``messages`` with recall as a dedicated prompt section.

    The recalled context rides on the most recent *assistant* turn, immediately
    before the current user message. That keeps memories out of user speech,
    leaves every real user turn untouched (so the persisted history stays a
    stable prefix), and still ends on a user turn.

    If there is no user turn to answer, or no assistant turn preceding it,
    ``messages`` is returned unchanged.
    """
    output = [dict(message) for message in messages]

    user_index = _latest_user_index(output)
    if user_index is None:
        return output

    carrier = user_index - 1
    if carrier < 0 or output[carrier].get("role") != "assistant":
        return output

    block = build_recalled_context(
        entries,
        token_budget=token_budget,
        count_tokens=count_tokens,
        recent_messages=messages,
    )
    if not block:
        return output

    output[carrier]["content"] = (
        f"{output[carrier]['content']}{_SECTION_SEPARATOR}{block}"
    )
    return output


def _latest_user_index(messages: list[dict]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            return index
    return None
