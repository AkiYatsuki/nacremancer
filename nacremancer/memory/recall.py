"""Keyword recall over the memory graph.

Passive recall searches facts and associations but never imagination nodes.
Dreaming uses the same underlying search through ``dreaming.search_nodes``.
"""

from __future__ import annotations

import re

from .models import Node
from .store import SQLite

_WORD = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]+"
)

_STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from how i in is it its "
    "me my of on or our she that the their them they this those to us was we "
    "were what when where which who why you your".split()
)

# Chat filler and light verbs match almost any casual memory. Dropping them
# keeps a single coincidence ("some") from dragging in an unrelated episode,
# and lets a meta question ("what were we talking about last time") fall back
# to the person's recent memories instead of keyword-matching noise.
_FILLER_WORDS = frozenset(
    "about actually already also any anything around back been being bit bout "
    "conversation could did discussed do does doing dunno earlier feel get gets "
    "getting go going gonna got gotta guess happened just kinda know last lately "
    "like little lot maybe much need now okay ok pretty really recall recently "
    "remember remembered remembering right say said something some still stuff "
    "sure take talk talked talking tell than thank thanks that thats then thing "
    "things think time today want wanna way well yeah yes yesterday".split()
)

_MIN_TERM_CHARS = 3

DEFAULT_TYPES: tuple[str, ...] = ("fact", "association")


def _content_terms(query: str) -> list[str]:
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


def _cjk_terms(query: str) -> list[str]:
    return [term for term in _CJK.findall(query or "") if len(term) >= 2]


def _text(node: Node) -> str:
    return " ".join(
        part
        for part in (
            node.content,
            node.topic.name if node.topic else None,
            " ".join(node.keywords),
        )
        if part
    ).lower()


def _timestamp(node: Node) -> str:
    return node.happened_at or node.created_at


def recall(
    store: SQLite,
    query: str = "",
    *,
    limit: int = 5,
    with_whom: str | None = None,
    topic: str | None = None,
    types: tuple[str, ...] | list[str] | None = None,
    cursor: str | int | None = None,
) -> list[Node]:
    """Search fact/association nodes.

    An empty query returns recent nodes only when ``with_whom`` or ``topic`` is
    given (the session-continuity path). ``cursor`` is an offset into the
    ranked result list, used for pagination by dreaming.
    """
    if limit <= 0:
        return []
    selected_types = tuple(types) if types else DEFAULT_TYPES
    terms = _content_terms(query)
    if not terms and not _cjk_terms(query):
        if with_whom is None and topic is None:
            return []
        return store.recent(
            limit=limit,
            types=selected_types,
            with_whom=with_whom,
            topic=topic,
        )

    search_terms = list(dict.fromkeys(terms + _cjk_terms(query)))
    candidates = store.search_like(
        search_terms,
        types=selected_types,
        with_whom=with_whom,
        topic=topic,
    )
    scored: list[tuple[int, str, Node]] = []
    for node in candidates:
        text = _text(node)
        score = sum(1 for term in search_terms if term in text)
        if score:
            scored.append((score, _timestamp(node), node))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    offset = 0
    if cursor not in (None, ""):
        try:
            offset = max(0, int(cursor))
        except TypeError, ValueError:
            offset = 0

    selected: list[Node] = []
    seen_content: set[str] = set()
    for _, _, node in scored[offset:]:
        normalized = " ".join(node.content.lower().split())
        if normalized in seen_content:
            continue
        seen_content.add(normalized)
        selected.append(node)
        if len(selected) >= limit:
            break
    return selected
