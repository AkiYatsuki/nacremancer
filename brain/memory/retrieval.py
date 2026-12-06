"""Retrieval over derived memories (MEMORY.md §6.1–§6.3).

Keyword recall uses SQLite FTS5 only. A local embedding side index is
*optional*: when an embedder is supplied and the index is built, semantic
neighbours are fused with keyword hits via reciprocal-rank fusion. With no
embedder, or an empty index, recall degrades cleanly to FTS5.
"""

import hashlib
import math
import re
import struct
from typing import Protocol

from brain.memory.models import MemoryRecord, MemoryResult
from brain.memory.store import Store

_WORD = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]+")

# Common English function words add noise to an OR-query (they match nearly
# every memory). Dropping them keeps keyword recall precise; content words
# and CJK tokens pass through unchanged.
_STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from how i in is it its "
    "me my of on or our she that the their them they this those to us was we "
    "were what when where which who why you your".split()
)

# Reciprocal-rank-fusion constant (§6.2): dampens the weight of deep ranks.
_RRF_K = 60

# Below this cosine similarity, a semantic neighbour is treated as noise so
# recall can abstain instead of returning a false memory (§2.6).
MIN_SEMANTIC_SIMILARITY = 0.3


class Embedder(Protocol):
    """Minimal local embedder interface; any object with ``embed`` qualifies."""

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Dependency-free local embedder: stable feature hashing of word tokens.

    It is not a full semantic model, but it runs offline with no extra
    dependency and gives a real, rebuildable vector index to benchmark
    against keyword recall. A stronger local model can be plugged in via the
    same ``Embedder`` shape (see :class:`OllamaEmbedder`).
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _WORD.findall((text or "").lower()):
            if token in _STOPWORDS:
                continue
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dim
            sign = 1.0 if (value >> 1) & 1 else -1.0
            vector[index] += sign
        return _normalize(vector)


class OllamaEmbedder:
    """Optional real local embedding model served by Ollama (§6.3).

    ``ollama`` is already a project dependency; it is imported lazily so the
    memory package still imports cleanly where Ollama is absent. Any failure
    is treated as "no embeddings" by :func:`recall`, which falls back to FTS5.
    """

    def __init__(self, model: str = "nomic-embed-text") -> None:
        self.model = model

    def embed(self, text: str) -> list[float]:
        import ollama

        response = ollama.embeddings(model=self.model, prompt=text)
        return [float(value) for value in response["embedding"]]


def _cjk_terms(query: str) -> list[str]:
    """CJK runs need a substring fallback: FTS5 does not split them (§6.1)."""
    return _CJK.findall(query or "")


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 OR-query."""
    words = [
        word for word in _WORD.findall(query or "") if word.lower() not in _STOPWORDS
    ]
    return " OR ".join(f'"{word}"' for word in words)


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return vector
    return [value / norm for value in vector]


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(blob: bytes, dim: int) -> list[float]:
    return list(struct.unpack(f"<{dim}f", blob))


# -- keyword index ---------------------------------------------------------


def rebuild_index(store: Store) -> None:
    """Rebuild the keyword index from the stored memory rows."""
    store.rebuild_memory_fts()


# -- semantic side index ---------------------------------------------------


def _embed_text(embedder: Embedder, record) -> list[float]:
    text = (
        record.content if not record.subject else f"{record.content} {record.subject}"
    )
    return _normalize(embedder.embed(text))


def index_memory_embedding(
    store: Store, memory_id: str, embedder: Embedder, updated_at: str
) -> bool:
    """Embed one stored memory into the side index. Returns success."""
    record = store.get_memory(memory_id)
    if record is None:
        return False
    vector = _embed_text(embedder, record)
    if not vector:
        return False
    store.upsert_embedding(memory_id, _pack(vector), len(vector), updated_at)
    return True


def rebuild_semantic_index(store: Store, embedder: Embedder, updated_at: str) -> int:
    """Rebuild the embedding side index from stored memories; return count."""
    records = store.all_memories()
    store.clear_embeddings()
    indexed = 0
    for record in records:
        vector = _embed_text(embedder, record)
        if not vector:
            continue
        store.upsert_embedding(record.id, _pack(vector), len(vector), updated_at)
        indexed += 1
    return indexed


def _search_semantic(
    store: Store,
    query: str,
    embedder: Embedder,
    limit: int,
    *,
    min_similarity: float = MIN_SEMANTIC_SIMILARITY,
) -> list[MemoryResult]:
    query_vector = _normalize(embedder.embed(query))
    if not query_vector:
        return []

    scored: list[tuple[float, MemoryRecord]] = []
    for memory_id, blob, dim in store.all_embeddings():
        vector = _unpack(blob, dim)
        if len(vector) != len(query_vector):
            continue
        similarity = sum(a * b for a, b in zip(query_vector, vector))
        record = store.get_memory(memory_id)
        if (
            record is not None
            and record.status not in ("superseded", "archived")
            and similarity >= min_similarity
        ):
            scored.append((similarity, record))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        MemoryResult(
            memory=record,
            sources=tuple(store.get_memory_sources(record.id)),
            score=similarity,
        )
        for similarity, record in scored[:limit]
    ]


# -- public recall ---------------------------------------------------------


def recall(
    store: Store,
    query: str,
    limit: int = 5,
    *,
    now: str | None = None,
    embedder: Embedder | None = None,
) -> list[MemoryResult]:
    """Return relevant memories, fusing keyword and optional semantic hits."""
    if limit <= 0:
        return []

    keyword: list[tuple[MemoryRecord, float]] = []
    match = _fts_query(query)
    if match:
        keyword = store.search_memory_fts(match, limit)

    semantic: list[MemoryResult] = []
    if embedder is not None:
        try:
            semantic = _search_semantic(store, query, embedder, limit)
        except Exception:
            # Optional path: any embedder/index failure degrades to keyword.
            semantic = []

    # Multilingual fallback for scripts FTS5 cannot tokenize (e.g. CJK).
    like_records = store.search_memory_like(_cjk_terms(query), limit)

    if not keyword and not semantic and not like_records:
        return []

    scores: dict[str, float] = {}
    records: dict[str, MemoryRecord] = {}
    for rank, (record, _rank) in enumerate(keyword):
        records[record.id] = record
        scores[record.id] = scores.get(record.id, 0.0) + 1.0 / (_RRF_K + rank + 1)
    for rank, result in enumerate(semantic):
        record = result.memory
        records[record.id] = record
        scores[record.id] = scores.get(record.id, 0.0) + 1.0 / (_RRF_K + rank + 1)
    for rank, record in enumerate(like_records):
        records[record.id] = record
        scores[record.id] = scores.get(record.id, 0.0) + 1.0 / (_RRF_K + rank + 1)

    ordered = sorted(scores, key=lambda memory_id: scores[memory_id], reverse=True)[
        :limit
    ]
    results = [
        MemoryResult(
            memory=records[memory_id],
            sources=tuple(store.get_memory_sources(memory_id)),
            score=scores[memory_id],
        )
        for memory_id in ordered
    ]

    if now is not None:
        for result in results:
            store.touch_recalled(result.memory.id, now)
    return results
