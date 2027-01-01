"""Keyword recall over memory entries.

FTS5 handles the common case; a CJK substring fallback covers scripts FTS5
does not tokenize. There is deliberately no embedding index here: the design
is lightweight first, and semantic search can be added behind this same
``recall`` function if a measured need appears.
"""

import re

from brain..models import MemoryEntry
from brain..store import Store

_WORD = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]+"
)

# Common English function words add noise to an OR-query (they match nearly
# every memory). Dropping them keeps keyword recall precise; content words
# and CJK tokens pass through unchanged.
_STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from how i in is it its "
    "me my of on or our she that the their them they this those to us was we "
    "were what when where which who why you your".split()
)

# Chat filler and light verbs match almost any casual memory. Dropping them
# keeps a single coincidence ("some") from dragging in an unrelated episode.
_FILLER_WORDS = frozenset(
    "about actually already also any anything around back been being bit bout "
    "conversation could did discussed do does doing dunno earlier feel get gets "
    "getting go going gonna got gotta guess happened just kinda know last lately "
    "like little lot maybe much need now okay ok pretty really recall recently "
    "remember remembered remembering right say said something some still stuff "
    "sure take talk talked talking tell than thank thanks that thats then thing "
    "things think time today want wanna way well yeah yes yesterday".split()
)

_MIN_TERM_CHARS = 3  # shorter ASCII tokens ("ok", "hm") carry little signal
# Queries with this many content terms must share at least two of them with a
# memory. At exactly two terms a single strong overlap is still evidence: a
# probe like "Neovim editor" is answered by "...edits code in Neovim."
_STRONG_QUERY_TERMS = 3
_MIN_SHARED_TERMS = 2

_RRF_K = 60  # dampens the weight of deep ranks when fusing FTS and LIKE hits


def _cjk_terms(query: str) -> list[str]:
    """CJK runs need a substring fallback: FTS5 does not split them."""
    return _CJK.findall(query or "")


def _content_terms(query: str) -> list[str]:
    """Distinct lowercased content terms a recalled memory must share."""
    terms: list[str] = []
    for word in _WORD.findall(query or ""):
        lower = word.lower()
        if lower in _STOPWORDS or lower in _FILLER_WORDS:
            continue
        if _CJK.search(word):
            if len(word) < 2:
                continue
        elif len(lower) < _MIN_TERM_CHARS:
            continue
        if lower not in terms:
            terms.append(lower)
    return terms


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 OR-query of content terms."""
    return " OR ".join(f'"{term}"' for term in _content_terms(query))


def _entry_text(entry: MemoryEntry) -> str:
    return " ".join(
        part for part in (entry.content, entry.topic, " ".join(entry.keywords)) if part
    ).lower()


def _shared_terms(entry: MemoryEntry, terms: list[str]) -> int:
    text = _entry_text(entry)
    return sum(1 for term in terms if term in text)


def _min_shared_terms(terms: list[str]) -> int:
    return _MIN_SHARED_TERMS if len(terms) >= _STRONG_QUERY_TERMS else 1


def recall(
    store: Store,
    query: str,
    limit: int = 5,
    *,
    with_whom: str | None = None,
    topic: str | None = None,
) -> list[MemoryEntry]:
    """Return relevant entries, optionally scoped to one person and/or topic.

    An empty query is still useful when ``with_whom`` or ``topic`` is given: it
    returns the most recent matching memories, which is the "recall by person /
    by kind" path described in MEMORY.md. With none of them, recall abstains
    rather than matching noise.
    """
    if limit <= 0:
        return []

    terms = _content_terms(query)
    if not terms:
        return (
            store.recent_entries(limit, with_whom=with_whom, topic=topic)
            if with_whom is not None or topic is not None
            else []
        )

    keyword = store.search_fts(
        _fts_query(query), limit * 2, with_whom=with_whom, topic=topic
    )
    like = store.search_like(
        _cjk_terms(query), limit * 2, with_whom=with_whom, topic=topic
    )

    required = _min_shared_terms(terms)
    scores: dict[str, float] = {}
    entries: dict[str, MemoryEntry] = {}
    for hits in (keyword, like):
        for rank, entry in enumerate(hits):
            if _shared_terms(entry, terms) < required:
                continue
            entries[entry.id] = entry
            scores[entry.id] = scores.get(entry.id, 0.0) + 1.0 / (_RRF_K + rank + 1)

    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    selected: list[MemoryEntry] = []
    seen_content: set[str] = set()
    for entry_id in ordered:
        entry = entries[entry_id]
        # Near-duplicate memories otherwise fill the limit and crowd out the
        # more detailed entry (e.g. three identical "anxious about 408 exam"
        # notes before the one naming the subjects).
        normalized = " ".join(entry.content.lower().split())
        if normalized in seen_content:
            continue
        seen_content.add(normalized)
        selected.append(entry)
        if len(selected) >= limit:
            break
    return selected
