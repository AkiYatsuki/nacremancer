"""Shared Topic registry helpers for facts and associations.

A Topic is a registry row (``id``, semantic ``name``, optional presentation
``emoji``, deterministic ``normalized`` key) referenced by ``Node.topic_id``.
It is navigation/indexing metadata, not a graph node.

Emoji is presentation only: it is never part of ``normalized`` identity and is
never used for matching. Reusing a Topic keeps its canonical name and emoji.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import unicodedata
import uuid
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from .models import Topic

if TYPE_CHECKING:
    from .store import SQLite

logger = logging.getLogger(__name__)

# Session continuity entries still use ``Memory.remember(topic=...)`` with these
# labels. They become Topic rows for FK integrity, but stay excluded from
# ordinary topic candidates and similarity matching.
RESERVED_TOPICS = frozenset({"session_scene", "session_summary"})

TOPIC_CANDIDATE_LIMIT = 12
TOPIC_SCAN_LIMIT = 200

# Without an LLM judge (associations / direct writes), only merge lexically
# near-identical topic names; otherwise create a new Topic.
TOPIC_AUTO_REUSE_THRESHOLD = 0.6

# Deterministic presentation icons for legacy Topics that predate emoji.
# First matching rule wins; the fallback keeps every backfilled Topic visible.
_EMOJI_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("session_scene",), "🕯️"),
    (("session_summary",), "📜"),
    (("personality", "mbti", "identity", "self", "性格", "人格", "自我"), "🪞"),
    (("relationship", "companion", "关系", "陪伴"), "💞"),
    (
        (
            "anxiety",
            "exam",
            "study",
            "academic",
            "graduate",
            "study",
            "考试",
            "学习",
            "学业",
        ),
        "📚",
    ),
    (
        (
            "coding",
            "code",
            "program",
            "project",
            "development",
            "technical",
            "编程",
            "代码",
            "项目",
        ),
        "💻",
    ),
    (("music", "musical", "guitar", "piano", "jazz", "音乐", "吉他"), "🎸"),
    (("travel", "trip", "vacation", "旅行"), "✈️"),
    (("family", "home", "parent", "sister", "brother", "家人", "家庭"), "🏠"),
    (("work", "job", "career", "工作", "职业"), "💼"),
    (("health", "allergy", "medical", "sleep", "健康", "过敏"), "🩺"),
    (("coffee", "food", "cook", "dinner", "eat", "咖啡", "美食", "吃"), "☕"),
    (("pet", "cat", "dog", "宠物"), "🐾"),
    (("friend", "social", "plan", "朋友", "计划", "社交"), "🗓️"),
    (("mood", "feeling", "emotion", "心情", "情绪"), "🌤️"),
    (("goal", "passion", "interest", "目标", "兴趣", "理想"), "✨"),
)

_TOPIC_EMOJI_FALLBACK = "🏷️"


def infer_topic_emoji(name: object) -> str:
    """Deterministic icon for a legacy Topic name (no LLM, no semantic merge)."""
    text = normalize_topic_name(name)
    for keywords, emoji in _EMOJI_RULES:
        if any(keyword in text for keyword in keywords):
            return emoji
    return _TOPIC_EMOJI_FALLBACK


def backfill_topic_emojis(store: "SQLite") -> int:
    """Fill missing emoji on legacy Topics; returns the number updated."""
    try:
        topics = store.topics_missing_emoji()
    except Exception:
        return 0
    updated = 0
    for topic in topics:
        if store.set_topic_emoji(topic.id, infer_topic_emoji(topic.name)):
            updated += 1
    return updated


_WORD = re.compile(r"\w+", re.UNICODE)
_TOPIC_STOPWORDS = frozenset(
    "a an and are as at be by for from in into is it its of on or the to with "
    "user users ani about current situation background goals plans interests".split()
)


def clean_topic(value: object) -> str | None:
    """Return a trimmed topic string, or ``None`` when empty/invalid."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text or None


def split_topic_label(value: object) -> tuple[str, str | None] | None:
    """Split a proposal label into ``(semantic name, leading emoji or None)``.

    ``"🎸 Music"`` -> ``("Music", "🎸")``; ``"music"`` -> ``("music", None)``.
    Emoji-only input falls back to using the whole trimmed label as the name.
    """
    text = clean_topic(value)
    if text is None:
        return None
    # Collect leading emoji characters (never whitespace) as presentation.
    emoji_end = 0
    while emoji_end < len(text) and not text[emoji_end].isspace():
        ch = text[emoji_end]
        if ch in ("\u200d", "\ufe0e", "\ufe0f") or unicodedata.category(ch) in {
            "So",
            "Sk",
            "Cf",
        }:
            emoji_end += 1
        else:
            break
    if emoji_end == 0:
        return (" ".join(text.split()), None)
    emoji = text[:emoji_end].strip()
    name = text[emoji_end:].strip()
    if not name:
        return (text, None)
    return (" ".join(name.split()), emoji or None)


def normalize_topic_name(name: object) -> str:
    """Deterministic matching key derived from the semantic name only."""
    if isinstance(name, Topic):
        name = name.name
    text = clean_topic(name)
    if text is None:
        return ""
    return " ".join(text.casefold().split())


# Back-compat alias for callers written against the string-topic helper.
def topic_key(topic: object) -> str:
    if isinstance(topic, Topic):
        return topic.normalized
    split = split_topic_label(topic)
    return normalize_topic_name(split[0]) if split else ""


def _topic_name(topic: object) -> str:
    if isinstance(topic, Topic):
        return topic.name
    split = split_topic_label(topic)
    return split[0] if split else ""


def _topic_terms(topic: object) -> set[str]:
    key = normalize_topic_name(_topic_name(topic))
    return {
        term
        for term in _WORD.findall(key)
        if len(term) >= 2 and term not in _TOPIC_STOPWORDS
    }


def topic_similarity(proposed: object, candidate: object) -> float:
    """Lexical name similarity in ``[0, 1]``; 1.0 means the same normalized name."""
    left = normalize_topic_name(_topic_name(proposed))
    right = normalize_topic_name(_topic_name(candidate))
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_terms = _topic_terms(proposed)
    right_terms = _topic_terms(candidate)
    jaccard = 0.0
    if left_terms and right_terms:
        union = left_terms | right_terms
        jaccard = len(left_terms & right_terms) / len(union)
    containment = 0.0
    if left in right or right in left:
        shorter = min(len(left), len(right))
        containment = shorter / max(len(left), len(right))
    return max(jaccard, containment)


def list_topics(store: "SQLite", *, limit: int = TOPIC_CANDIDATE_LIMIT) -> list[Topic]:
    """Bounded existing Topic records, most recently used first."""
    if limit <= 0:
        return []
    try:
        return store.list_topics(limit=limit, exclude_normalized=RESERVED_TOPICS)
    except Exception:
        return []


def find_similar_topics(
    store: "SQLite",
    proposed: object,
    *,
    limit: int = TOPIC_CANDIDATE_LIMIT,
) -> list[Topic]:
    """Bounded existing-Topic shortlist ranked by name similarity to ``proposed``."""
    name = _topic_name(proposed)
    normalized = normalize_topic_name(name)
    if not normalized or normalized in RESERVED_TOPICS or limit <= 0:
        return []
    scored: list[tuple[float, Topic]] = []
    for topic in list_topics(store, limit=TOPIC_SCAN_LIMIT):
        score = topic_similarity(name, topic)
        if score > 0:
            scored.append((score, topic))
    scored.sort(key=lambda item: (-item[0], item[1].normalized, item[1].id))
    return [topic for _, topic in scored[:limit]]


def get_or_create_topic(store: "SQLite", name: str, emoji: str | None = None) -> Topic:
    """Return the exact-normalized Topic, creating it only when absent.

    Existing canonical name and emoji are preserved; a new emoji never
    overwrites an existing Topic's presentation value.
    """
    clean_name = clean_topic(name)
    if clean_name is None:
        raise ValueError("topic name must be non-empty text")
    clean_emoji = clean_topic(emoji)
    normalized = normalize_topic_name(clean_name)
    existing = store.get_topic_by_normalized(normalized)
    if existing is not None:
        return existing
    topic = Topic(
        id=uuid.uuid4().hex,
        name=clean_name,
        emoji=clean_emoji,
        normalized=normalized,
    )
    try:
        store.insert_topic(topic)
    except sqlite3.IntegrityError:
        existing = store.get_topic_by_normalized(normalized)
        if existing is not None:
            return existing
        raise
    return topic


def topic_from_label(store: "SQLite", label: object) -> Topic | None:
    """Exact-only label conversion used by migrations (no fuzzy/LLM merge)."""
    split = split_topic_label(label)
    if split is None:
        return None
    name, emoji = split
    return get_or_create_topic(store, name, emoji)


def _parse_topic_choice(raw: object) -> Any:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
        return None


def choose_topic_with_llm(
    proposed_name: str,
    proposed_emoji: str | None,
    candidates: Sequence[Topic],
    *,
    chat_fn: Callable[..., Any],
    model: str = "",
) -> Topic | None:
    """Ask the model to pick a candidate Topic ID or choose ``null`` for new.

    The reply is validated against the actual candidate ID set; an invalid or
    failed reply means "create new", never a fabricated match.
    """
    by_id = {topic.id: topic for topic in candidates}
    lines = "\n".join(f"- id={topic.id}: {topic.display}" for topic in candidates)
    proposed_label = (
        f"{proposed_emoji} {proposed_name}" if proposed_emoji else proposed_name
    )
    prompt = (
        "You are matching a memory topic to an existing topic registry.\n\n"
        f"Proposed topic: {proposed_label}\n\n"
        f"Existing similar topics:\n{lines}\n\n"
        "Choose one existing topic id ONLY when it means the same concept as "
        "the proposed topic. Otherwise choose null to create a new topic.\n\n"
        'Output ONLY JSON: {"matched_topic_id": "<existing id>" | null}'
    )
    try:
        response = chat_fn(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": 0.0, "num_predict": 80},
        )
    except Exception:  # matching is best-effort; never block a write
        logger.debug("topic match skipped", exc_info=True)
        return None

    message = getattr(response, "message", None)
    content = getattr(message, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("message", {}).get("content")
    payload = _parse_topic_choice(content)
    if not isinstance(payload, dict):
        return None
    matched_id = payload.get("matched_topic_id")
    if not isinstance(matched_id, str):
        return None
    return by_id.get(matched_id.strip())


def assign_topic(
    store: "SQLite",
    proposed: object,
    *,
    chat_fn: Callable[..., Any] | None = None,
    model: str = "",
) -> Topic | None:
    """Resolve a proposed label to a Topic record (reuse or create).

    Order: exact normalized match -> bounded similar candidates -> LLM or
    conservative deterministic match -> create a new Topic. Missing/invalid
    proposals return ``None``.
    """
    split = split_topic_label(proposed)
    if split is None:
        return None
    name, emoji = split
    normalized = normalize_topic_name(name)
    if not normalized:
        return None
    existing = store.get_topic_by_normalized(normalized)
    if existing is not None:
        return existing
    if normalized in RESERVED_TOPICS:
        return get_or_create_topic(store, name, emoji)

    candidates = find_similar_topics(store, name)
    if candidates:
        if chat_fn is not None:
            selected = choose_topic_with_llm(
                name, emoji, candidates, chat_fn=chat_fn, model=model
            )
            if selected is not None:
                return selected
        else:
            best = candidates[0]
            if topic_similarity(name, best) >= TOPIC_AUTO_REUSE_THRESHOLD:
                return best
    return get_or_create_topic(store, name, emoji)


def resolve_topic_for_store(store: "SQLite", proposed: object) -> Topic | None:
    """Write-layer resolution shared by Fact and Association writes."""
    return assign_topic(store, proposed)


def topic_candidates_block(topics: Sequence[Topic | str]) -> str:
    """Prompt block listing existing topics the model may reuse."""
    if not topics:
        return ""
    lines = []
    has_ids = any(isinstance(topic, Topic) for topic in topics)
    for topic in topics:
        if isinstance(topic, Topic):
            lines.append(f"- {topic.id}: {topic.display}")
        else:
            lines.append(f"- {topic}")
    instruction = (
        "reuse one by id when it semantically fits"
        if has_ids
        else "reuse the exact label when it semantically fits"
    )
    return (
        f"Existing topics ({instruction}; otherwise create a new topic):\n"
        + "\n".join(lines)
        + "\n\n"
    )
