# Retrieval benchmark: semantic vs keyword

Recorded for ticket #9 (MEMORY.md §10 Phase 4). Reproduce with:

```sh
python -m brain.memory.benchmark
```

## Setup

- 12 synthetic Ani-specific episodes from `brain/memory/benchmark.py`.
- Recall limit: top 3.
- Keyword: SQLite FTS5 + `bm25`, stopwords dropped.
- Semantic: optional `HashingEmbedder` side index, fused with keyword hits by
  reciprocal-rank fusion. A conservative cosine floor of `0.3` lets recall
  abstain instead of returning a weak neighbour.
- Metrics: paraphrase recall@3 (expected episode returned) and false-memory
  rate (unrelated abstention queries that returned anything).

## Results

| Metric | Keyword | Semantic (+ keyword) |
| --- | ---: | ---: |
| Paraphrase recall@3 | 0.0833 | 0.0833 |
| False-memory rate | 0.0 | 0.0 |
| Keyword-probe recall@3 | 1.0 | 1.0 |

## Interpretation

The built-in `HashingEmbedder` is a dependency-free feature-hashing index, not
a true semantic model. On the paraphrase set it does **not** improve recall
over keyword retrieval, and without the conservative similarity floor it
introduces **false memories** through hash collisions on unrelated queries.

## Decision

**Do not add an embedding dependency.** The semantic path stays implemented
but optional and off by default (`Memory(..., embedder=None)`): it is a clean
seam to re-benchmark with a real local embedding model later. Keep it only if
a future run shows higher paraphrase recall with an equal-or-lower
false-memory rate. Keyword FTS5 remains the default recall path.
