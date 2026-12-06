"""Session-boundary candidate extraction (MEMORY.md §5.2–§5.3).

v0.1 uses a deterministic salience gate instead of an LLM extraction call:
substantive user statements become ``episode`` memories that cite the exact
archived message(s) they came from. When a session contributes at least two
new episodes, one ``reflection`` links them. A structured LLM extractor can
replace ``propose_episodes`` later without changing the validated write path.
"""

import re

from brain.memory.models import MemoryCandidate, MessageRecord

MIN_EPISODE_CHARS = 32  # Latin-script default; see min_episode_chars()
CJK_MIN_EPISODE_CHARS = 12  # CJK packs ~2.5x the meaning per character
CJK_DOMINANT_SHARE = 0.3
MAX_EPISODE_CHARS = 400
MAX_REFLECTION_TOPIC_CHARS = 60

# Han, kana, hangul: scripts where one character carries roughly a word.
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def min_episode_chars(text: str, *, min_chars: int = MIN_EPISODE_CHARS) -> int:
    """Salience threshold for ``text``, scaled down for CJK-dominant writing.

    ``len()`` counts characters, so a flat 32 is one sentence in English
    (~6 words) but a paragraph in Chinese (~12 words). Ordinary Chinese turns
    run 12-16 characters, so a flat gate drops every one of them.
    """
    visible = sum(1 for char in text if not char.isspace())
    if not visible:
        return min_chars
    dense = len(_CJK.findall(text))
    if dense / visible < CJK_DOMINANT_SHARE:
        return min_chars
    return min(CJK_MIN_EPISODE_CHARS, min_chars)


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def propose_episodes(
    messages: list[MessageRecord], *, min_chars: int = MIN_EPISODE_CHARS
) -> list[MemoryCandidate]:
    """Salience gate: substantive user turns become provenance-backed episodes.

    Each candidate cites the user message and, when present, the assistant
    reply that follows it. Short or assistant-only turns are ignored.
    """
    candidates: list[MemoryCandidate] = []
    for index, message in enumerate(messages):
        if message.role != "user":
            continue
        text = message.content.strip()
        if len(text) < min_episode_chars(text, min_chars=min_chars):
            continue

        source_ids = [message.id]
        for following in messages[index + 1 :]:
            if following.role == "assistant":
                source_ids.append(following.id)
                break
            if following.role == "user":
                break

        candidates.append(
            MemoryCandidate(
                kind="episode",
                content=_short(text, MAX_EPISODE_CHARS),
                source_message_ids=source_ids,
                confidence="observed",
            )
        )
    return candidates


def propose_reflection(
    episodes: list, source_message_ids: list[str]
) -> MemoryCandidate | None:
    """Aggregate >=2 episodes into one observed reflection (never a fact)."""
    if len(episodes) < 2 or not source_message_ids:
        return None
    topics = "; ".join(
        _short(episode.content, MAX_REFLECTION_TOPIC_CHARS) for episode in episodes[:3]
    )
    return MemoryCandidate(
        kind="reflection",
        content=f"This session covered {len(episodes)} durable topics: {topics}.",
        source_message_ids=source_message_ids,
        source_memory_ids=[episode.id for episode in episodes],
        confidence="inferred",
    )


def extract_session(
    memory, session_id: str, *, min_chars: int = MIN_EPISODE_CHARS
) -> list[str]:
    """Extract episodes (and one reflection) for a finished session.

    Idempotent: messages already covered by an episode are skipped, so calling
    this more than once does not duplicate memories.
    """
    messages = memory.get_messages(session_id)
    created: list[str] = []

    for candidate in propose_episodes(messages, min_chars=min_chars):
        already_covered = any(
            memory.find_memory_for_source(message_id, "episode")
            for message_id in candidate.source_message_ids
        )
        if not already_covered:
            created.append(memory.remember(candidate))

    episodes = [memory.get_memory(memory_id) for memory_id in created]
    episodes = [episode for episode in episodes if episode is not None]
    if len(episodes) >= 2:
        source_ids: set[str] = set()
        for episode in episodes:
            source_ids.update(
                source.message_id for source in memory.get_memory_sources(episode.id)
            )
        reflection = propose_reflection(episodes, sorted(source_ids))
        if reflection is not None:
            memory.remember(reflection)

    return created
