"""Deterministic selection of a bounded memory subset for Dreaming runs.

Dreaming does not need every long-term memory on every run. Sending all of
them to a small local model can overflow its context and drown out relevant
memories. Selection is deterministic (no pure random sampling):

* new Experience Events are always included in full;
* merged/rolled_back memories are excluded;
* candidates are ranked by event relevance, importance, freshness, confidence,
  core-memory priority, and a rotation term based on ``last_dreamed_at`` so
  old memories are eventually revisited;
* selection stops at a memory-count and token budget.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from brain.memory.dreaming.consolidation import estimate_prompt_tokens
from brain.memory.dreaming.forgetting import decay_factor

DEFAULT_MEMORY_SELECTION_LIMIT = 50
DEFAULT_MEMORY_SELECTION_MAX_TOKENS = 1400
DEFAULT_ROTATION_DAYS = 30.0
_EXCLUDED_LIFECYCLE_STATES = frozenset({"merged", "rolled_back"})
_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have in is it its of on or "
    "that the this to user was were with".split()
)


def _parse_time(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _terms(text: str | None) -> set[str]:
    if not text:
        return set()
    return {
        token.lower()
        for token in _TOKEN_RE.findall(str(text))
        if token.lower() not in _STOPWORDS
    }


def _memory_terms(memory: dict[str, Any]) -> set[str]:
    keywords = memory.get("keywords") or ()
    if isinstance(keywords, str):
        keywords = keywords.split()
    return _terms(
        " ".join(
            [
                str(memory.get("content") or ""),
                str(memory.get("topic") or ""),
                " ".join(str(item) for item in keywords),
                str(memory.get("with_whom") or ""),
            ]
        )
    )


def _event_profile(events: list[dict[str, Any]]) -> dict[str, Any]:
    terms: set[str] = set()
    topics: set[str] = set()
    whos: set[str] = set()
    for event in events:
        if not isinstance(event, dict):
            continue
        terms |= _terms(event.get("content"))
        terms |= _terms(event.get("topic"))
        keywords = event.get("keywords") or ()
        if isinstance(keywords, str):
            keywords = keywords.split()
        for keyword in keywords:
            terms |= _terms(str(keyword))
        topic = str(event.get("topic") or "").strip().lower()
        if topic:
            topics.add(topic)
        who = str(event.get("with_whom") or "").strip().lower()
        if who:
            whos.add(who)
    return {"terms": terms, "topics": topics, "whos": whos}


def _freshness(memory: dict[str, Any], now_dt: datetime) -> float:
    anchor = _parse_time(
        memory.get("updated_at")
        or memory.get("recorded_at")
        or memory.get("happened_at")
    )
    if anchor is None:
        return 1.0
    age_days = max(0.0, (now_dt - anchor).total_seconds() / 86400.0)
    return decay_factor(age_days, 30.0)


def _rotation(memory: dict[str, Any], now_dt: datetime) -> float:
    last = _parse_time(memory.get("last_dreamed_at"))
    if last is None:
        return 1.0
    age_days = max(0.0, (now_dt - last).total_seconds() / 86400.0)
    return min(1.0, age_days / DEFAULT_ROTATION_DAYS)


def score_memory(
    memory: dict[str, Any],
    *,
    event_profile: dict[str, Any],
    now_dt: datetime,
) -> float:
    memory_terms = _memory_terms(memory)
    overlap = len(memory_terms & event_profile["terms"])
    relevance = min(1.0, overlap / 4.0)
    topic = str(memory.get("topic") or "").strip().lower()
    if topic and topic in event_profile["topics"]:
        relevance = min(1.0, relevance + 0.4)
    who = str(memory.get("with_whom") or "").strip().lower()
    if who and who in event_profile["whos"]:
        relevance = min(1.0, relevance + 0.2)

    try:
        importance = float(memory.get("importance") or 0.0)
    except (TypeError, ValueError):
        importance = 0.0
    importance_term = max(0.0, min(1.0, importance / 3.0))
    try:
        confidence = float(memory.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence_term = max(0.0, min(1.0, confidence))

    score = (
        0.40 * relevance
        + 0.20 * importance_term
        + 0.15 * _freshness(memory, now_dt)
        + 0.05 * confidence_term
        + 0.20 * _rotation(memory, now_dt)
    )
    if memory.get("core_kind"):
        score += 0.50
    if memory.get("lifecycle_state") == "dormant":
        # Dormant memories can still reactivate, but active ones win ties.
        score -= 0.05
    return round(score, 6)


def select_memories(
    memories: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    now: str | datetime,
    limit: int = DEFAULT_MEMORY_SELECTION_LIMIT,
    max_tokens: int = DEFAULT_MEMORY_SELECTION_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Return a bounded, deterministic subset of candidate memories."""
    if limit <= 0 or max_tokens <= 0:
        return []
    now_dt = _parse_time(now) or datetime.now(UTC)
    event_profile = _event_profile(events)
    candidates = [
        memory
        for memory in memories
        if memory.get("id")
        and memory.get("lifecycle_state") not in _EXCLUDED_LIFECYCLE_STATES
    ]
    ranked = sorted(
        candidates,
        key=lambda memory: (
            -score_memory(memory, event_profile=event_profile, now_dt=now_dt),
            str(memory.get("happened_at") or ""),
            str(memory.get("id")),
        ),
    )
    selected: list[dict[str, Any]] = []
    used_tokens = 0
    for memory in ranked:
        if len(selected) >= limit:
            break
        line = (
            f"- id={memory.get('id')} | version={memory.get('version')} | "
            f"{memory.get('content')}"
        )
        cost = estimate_prompt_tokens(line) + 1
        if selected and used_tokens + cost > max_tokens:
            continue
        selected.append(memory)
        used_tokens += cost

    order = {
        str(memory.get("id")): index for index, memory in enumerate(memories)
    }
    selected.sort(key=lambda memory: order.get(str(memory.get("id")), 0))
    return selected
