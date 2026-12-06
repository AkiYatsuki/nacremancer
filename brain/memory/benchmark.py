"""Retrieval benchmark: keyword vs semantic recall (MEMORY.md §10 Phase 4, §11).

Run::

    python -m brain.memory.benchmark

It seeds a small Ani-specific set of episodes, then measures paraphrase recall
and the false-memory rate for keyword-only recall and for the optional
semantic side index. The decision recorded in
``docs/memory/retrieval-benchmark.md`` is based on these numbers: no external
embedding dependency is added unless semantic recall beats keyword recall.
"""

import tempfile
from pathlib import Path

from brain.memory import Memory
from brain.memory.models import MemoryCandidate
from brain.memory.retrieval import HashingEmbedder

# Each case: a durable episode, a distinctive keyword probe, a paraphrase that
# shares little vocabulary, and an unrelated query that must abstain.
CASES: list[dict[str, str]] = [
    {
        "name": "prefill",
        "memory": "We traced the long prefill delay to cache eviction.",
        "message": "we traced the long prefill delay to cache eviction",
        "keyword": "prefill delay cache",
        "paraphrase": "why did generation feel slow right after startup?",
        "abstain": "quantum lattice gauge boson",
    },
    {
        "name": "rocinante",
        "memory": "The chat model is named Rocinante.",
        "message": "the chat model is named Rocinante",
        "keyword": "Rocinante chat model",
        "paraphrase": "what title did we give the assistant?",
        "abstain": "photosynthesis chlorophyll thylakoid",
    },
    {
        "name": "logic",
        "memory": "The user mainly uses Logic for music.",
        "message": "I mainly use Logic for music",
        "keyword": "Logic music",
        "paraphrase": "which sequencer does the user prefer?",
        "abstain": "volcanic basalt stratigraphy",
    },
    {
        "name": "ableton",
        "memory": "The user switched to Ableton in August.",
        "message": "I switched to Ableton in August",
        "keyword": "Ableton August",
        "paraphrase": "what replaced the earlier music program?",
        "abstain": "mycorrhizal fungal network",
    },
    {
        "name": "persona",
        "memory": "Ani is a goth girlfriend persona.",
        "message": "Ani is a goth girlfriend",
        "keyword": "goth girlfriend persona",
        "paraphrase": "how should the companion sound?",
        "abstain": "tectonic subduction zone",
    },
    {
        "name": "forge",
        "memory": "The project forge was built on weekends.",
        "message": "the project forge was built on weekends",
        "keyword": "forge weekends",
        "paraphrase": "when was the workshop assembled?",
        "abstain": "protein folding ribosome",
    },
    {
        "name": "warmup",
        "memory": "Cache eviction came from per-turn warmup.",
        "message": "cache eviction came from per-turn warmup",
        "keyword": "cache eviction warmup",
        "paraphrase": "what caused the repeated slowdown?",
        "abstain": "binary neutron star merger",
    },
    {
        "name": "voice",
        "memory": "The voice pipeline uses Fish Audio streaming.",
        "message": "the voice pipeline uses Fish Audio streaming",
        "keyword": "Fish Audio streaming",
        "paraphrase": "which speech service speaks the replies?",
        "abstain": "coral reef bleaching",
    },
    {
        "name": "history",
        "memory": "History trimming keeps twelve messages.",
        "message": "history trimming keeps twelve messages",
        "keyword": "history trimming twelve",
        "paraphrase": "how much conversation stays in context?",
        "abstain": "medieval trade guilds",
    },
    {
        "name": "archive",
        "memory": "The memory archive is SQLite with FTS5.",
        "message": "the memory archive is SQLite with FTS5",
        "keyword": "SQLite FTS5 archive",
        "paraphrase": "where are old conversations stored?",
        "abstain": "quantum entanglement decoherence",
    },
    {
        "name": "timing",
        "memory": "We used the stamp helper for timing logs.",
        "message": "we used the stamp helper for timing logs",
        "keyword": "stamp helper timing",
        "paraphrase": "how were the latency numbers printed?",
        "abstain": "glacial moraine sediment",
    },
    {
        "name": "startup",
        "memory": "The first reply suffered cold start prefill.",
        "message": "the first reply suffered cold start prefill",
        "keyword": "cold start prefill",
        "paraphrase": "why was the opening response delayed?",
        "abstain": "photosynthetic pigment absorption",
    },
]


def _seed(memory: Memory) -> dict[str, str]:
    ids: dict[str, str] = {}
    for case in CASES:
        message_id = memory.record_message("bench", "user", case["message"])
        ids[case["name"]] = memory.remember(
            MemoryCandidate(
                kind="episode",
                content=case["memory"],
                source_message_ids=[message_id],
            )
        )
    return ids


def _recall_ids(memory: Memory, query: str, limit: int) -> set[str]:
    return {result.memory.id for result in memory.recall(query, limit)}


def _metrics(memory: Memory, ids: dict[str, str], limit: int) -> dict[str, float]:
    paraphrase_hits = sum(
        1
        for case in CASES
        if ids[case["name"]] in _recall_ids(memory, case["paraphrase"], limit)
    )
    keyword_hits = sum(
        1
        for case in CASES
        if ids[case["name"]] in _recall_ids(memory, case["keyword"], limit)
    )
    false_hits = sum(1 for case in CASES if _recall_ids(memory, case["abstain"], limit))
    total = len(CASES)
    return {
        "paraphrase_recall": paraphrase_hits / total,
        "keyword_probe_recall": keyword_hits / total,
        "false_memory_rate": false_hits / total,
    }


def run_benchmark(*, embedder=None, limit: int = 3) -> dict:
    """Compare keyword-only and semantic recall on the bundled cases."""
    with tempfile.TemporaryDirectory() as tmp:
        plain = Memory(Path(tmp) / "keyword.sqlite3")
        try:
            keyword = _metrics(plain, _seed(plain), limit)
        finally:
            plain.close()

        if embedder is None:
            semantic = dict(keyword)
            embedder_name = None
        else:
            fused = Memory(Path(tmp) / "semantic.sqlite3", embedder=embedder)
            try:
                fused_ids = _seed(fused)
                fused.rebuild_semantic_index()
                semantic = _metrics(fused, fused_ids, limit)
            finally:
                fused.close()
            embedder_name = type(embedder).__name__

    improved = (
        semantic["paraphrase_recall"] > keyword["paraphrase_recall"]
        and semantic["false_memory_rate"] <= keyword["false_memory_rate"]
    )
    return {
        "cases": len(CASES),
        "limit": limit,
        "embedder": embedder_name,
        "keyword_paraphrase_recall": round(keyword["paraphrase_recall"], 4),
        "semantic_paraphrase_recall": round(semantic["paraphrase_recall"], 4),
        "keyword_false_memory_rate": round(keyword["false_memory_rate"], 4),
        "semantic_false_memory_rate": round(semantic["false_memory_rate"], 4),
        "keyword_probe_recall": round(keyword["keyword_probe_recall"], 4),
        "semantic_probe_recall": round(semantic["keyword_probe_recall"], 4),
        "semantic_improved": improved,
    }


def main() -> int:
    result = run_benchmark(embedder=HashingEmbedder())
    for key, value in result.items():
        print(f"{key}: {value}")
    decision = (
        "keep the semantic index enabled by default"
        if result["semantic_improved"]
        else "keep the semantic index optional and off by default"
    )
    print(f"decision: {decision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
