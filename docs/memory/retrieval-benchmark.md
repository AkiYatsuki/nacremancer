# Retrieval benchmark: semantic vs keyword

Recorded for ticket #14, which supersedes the original #9 numbers. Reproduce:

```sh
python -m nacremancer.memory.benchmark --embedder hashing   # offline, deterministic (default)
python -m nacremancer.memory.benchmark --embedder ollama    # real local embedding model
ollama pull nomic-embed-text                          # one-time, ~274 MB
```

## Setup

- **40 Ani-specific cases** from `nacremancer/memory/benchmark.py`: 28 English and
  12 Chinese, drawn from realistic Ani conversations (project/tech episodes and
  personal preferences). Each case pairs a durable episode with:
  - a distinctive **keyword** probe (must hit the episode),
  - a low-vocabulary-overlap **paraphrase** (the interesting query),
  - an unrelated **abstain** query that must return nothing.
- Recall limit: top 3 (`recall@3`).
- Keyword arm: SQLite FTS5 + `bm25`, stopwords dropped, with the CJK substring
  `LIKE` fallback (§6.1).
- Semantic arm: optional local embedding side index, fused with keyword hits by
  reciprocal-rank fusion, with the conservative cosine floor
  `MIN_SEMANTIC_SIMILARITY = 0.3` so recall can abstain.
- Two semantic arms are measured:
  - `HashingEmbedder` — dependency-free feature hashing (offline default).
  - `OllamaEmbedder(model="nomic-embed-text")` — a **real local embedding
    model** (768-dim) served by Ollama.
- Metrics: paraphrase recall@3 and false-memory rate (fraction of unrelated
  abstention queries that returned anything).

## Results

Overall (40 cases, recall@3):

| Metric                 | Keyword | + Hashing | + nomic-embed-text |
| ---------------------- | ------: | --------: | -----------------: |
| Paraphrase recall@3    |  0.1250 |    0.1250 |         **0.7750** |
| False-memory rate      |  0.0000 |    0.3750 |         **1.0000** |
| Keyword-probe recall@3 |  1.0000 |    1.0000 |             1.0000 |

By language (same runs):

| Language     | Keyword para | Hashing para | nomic para | Keyword FM | Hashing FM | nomic FM |
| ------------ | -----------: | -----------: | ---------: | ---------: | ---------: | -------: |
| English (28) |       0.1786 |       0.1786 |     0.8929 |     0.0000 |     0.3571 |   1.0000 |
| Chinese (12) |       0.0000 |       0.0000 |     0.5000 |     0.0000 |     0.4167 |   1.0000 |

Model used for the real arm: **`nomic-embed-text`** via Ollama.

## Interpretation

- **Real embeddings find paraphrases that keyword retrieval misses.** Overall
  paraphrase recall rises `0.125 → 0.775`; on English alone it rises
  `0.179 → 0.893`. This is the first concrete evidence that keyword FTS5 misses
  meaningful paraphrases, the trigger §6.3 asked us to measure.
- **But at the `0.3` cosine floor, `nomic-embed-text` fires on every unrelated
  query** (false-memory `1.0`). Two distinct effects are visible:
  1. nomic's cosine scale is high: many _unrelated English_ pairs still clear
     `0.3`. An exploratory sweep showed that raising the floor toward `0.5`
     drops English false-memory to ~`0.07` while keeping English recall near
     `0.86` (English only).
  2. **Chinese is degenerate.** Unrelated Chinese sentences embed at ~`0.97`
     cosine, so _no_ threshold fixes Chinese false memories. `nomic-embed-text`
     is an English-centric model; it does not separate Chinese text reliably.
- **`HashingEmbedder` is not semantic.** It gives no paraphrase gain over
  keyword and introduces false memories through hash collisions (`0.375`),
  confirming the original #9 result.

## Decision

Re-stated explicitly on the new 40-case numbers: **keep the semantic index
optional and off by default — but the earlier "no embedding dependency" reason
is now too strong.**

Real local embeddings clearly beat keyword on English paraphrase recall
(`0.179 → 0.893`), so embeddings are worth pursuing. They are not safe to turn
on by default yet because, with a single global threshold and an
English-centric model, they also produce false memories (`1.0` overall, `1.0`
on Chinese), violating the §10 acceptance bar ("improves paraphrase recall
without materially increasing false memories").

Concretely, before enabling semantic recall by default:

1. use a **multilingual** embedding model (the Chinese collapse is a model
   limitation, not a threshold problem), and
2. add a **language-aware similarity floor** (English works near `0.5`).

Until then, keep `Memory(..., embedder=None)` as the default. The rebuildable
side index remains the seam for re-benchmarking with a better model; keyword
FTS5 stays the default recall path.
