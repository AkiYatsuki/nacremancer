# Ani Memory
## Lightweight Memory Prototype Design

**Status:** Proposal / Prototype v0.1  
**Date:** 2026-12-06  
**Scope:** Ani's conversational memory for a short-context local model (currently Rocinante via Ollama).  
**Goal:** Long-lived, human-feeling continuity without turning Ani into a heavyweight memory-management platform.

---

## 1. Product intent

Ani should remember a shared life, not merely maintain a user profile.

A useful memory system preserves three different things:

1. **What happened**: conversations, events, shared experiences, decisions.
2. **What Ani understands**: durable facts, preferences, relationship context, and interpretations formed from experience.
3. **What is happening now**: the active topic, unfinished threads, and near-term state.

These are related, but they are not interchangeable. A short-context model should not carry its entire past in the prompt. The application retains experience externally and brings back a small, relevant slice when needed.

### Non-goals for v0.1

Do not build:
- a general-purpose agent operating system;
- a multi-agent memory workflow;
- a graph database or distributed vector database;
- an autonomous system that rewrites its own identity;
- recursive summaries where each summary is generated from the previous summary;
- a mandatory embedding pipeline or a model call on every message.

The first prototype should be understandable by one developer, inspectable in SQLite, and easy to migrate or replace.

---

## 2. Research review and decisions

### 2.1 MemGPT / Letta: borrow the hierarchy, not the operating system

MemGPT frames a limited context window as a memory hierarchy problem: a small active context is backed by larger external stores, and information is moved in and out as needed.

**Adopt:** a small stable prompt core; recent conversation as working context; external long-term memory retrieved only when relevant.

**Defer:** model-directed memory paging, interrupt-driven control flow, extensive self-editing memory tools.

Why: Ani already has an application-controlled conversation loop. The runtime, not Rocinante, should decide what is retrieved and how much context is used.

References:
- MemGPT paper: https://arxiv.org/abs/2310.08560
- Letta documentation: https://docs.letta.com/

### 2.2 Mem0: borrow write/read separation, not blind fact distillation

Mem0 separates memory writing (`add`) from reading (`search`). Its documented pipeline includes extraction, deduplication, embeddings, entity matching, and multi-signal retrieval. Its newer OSS v3 direction emphasizes additive extraction rather than silently overwriting old facts.

**Adopt:** deliberate write and read paths; candidate extraction rather than storing every utterance as a fact; duplicate checks; additive source-linked records; keyword retrieval before heavier semantic retrieval.

**Modify:** do not treat every conversation as a list of user facts. Retain the source conversation independently. Distinguish user statements, assistant statements, and Ani's interpretations. Represent updates as new evidence and status changes, never silent destructive replacement.

Why: an emotional turning point, joke, shared project milestone, or difficult conversation cannot be faithfully represented as a flat fact list.

References:
- Mem0 architecture: https://github.com/mem0ai/mem0/blob/main/docs/core-concepts/how-it-works.mdx
- Mem0 OSS v2→v3 migration notes: https://github.com/mem0ai/mem0/blob/main/docs/migration/oss-v2-to-v3.mdx
- Mem0 evaluation: https://docs.mem0.ai/core-concepts/memory-evaluation

### 2.3 Graphiti / Zep: borrow episodes, provenance, and temporal validity

Graphiti stores source episodes and extracts entities and time-aware facts tied back to those episodes. Its documentation describes `valid_at` / `invalid_at` timestamps and conflict handling. It also treats entity resolution as best-effort and prefers under-merging when identity is uncertain.

**Adopt:** every derived memory points to source messages or episodes; facts can become superseded without deleting history; distinguish when something was true from when Ani learned it; prefer two uncertain records over an incorrect merge.

**Defer:** graph database, automated ontology construction, broad entity extraction and graph summarization.

Why: a few SQLite tables and explicit links are enough for the first prototype. The valuable part is temporal provenance, not graph infrastructure.

References:
- Graphiti: https://github.com/getzep/graphiti
- Zep v4 graph creation: https://help.getzep.com/v4/how-graph-creation-works
- Zep fact timestamps: https://help.getzep.com/facts

### 2.4 A-MEM: borrow associative linking, defer autonomous memory evolution

A-MEM uses Zettelkasten-inspired notes with contextual descriptions, keywords, tags, and links to related memories. New memories can cause existing memory descriptions and attributes to evolve.

**Adopt later:** light links between related memories; retrieval that can follow a small number of links; thematic clusters that emerge from accumulated experiences.

**Do not adopt in v0.1:** automatic rewriting of old memory notes; unrestricted agentic restructuring.

Why: evolving an interpretation is useful; rewriting the evidence behind an earlier interpretation is dangerous. Old records remain immutable. New interpretations are appended and can explicitly supersede earlier interpretations.

References:
- NeurIPS 2025 paper: https://proceedings.neurips.cc/paper_files/paper/2025/hash/19909c36f51abc4856b4560aff3d36d6-Abstract-Conference.html
- Paper: https://arxiv.org/abs/2502.12110

### 2.5 Generative Agents: borrow experience and reflection

Generative Agents stores a natural-language memory stream of observations, reflections, and plans, then retrieves relevant records dynamically. Its key contribution for Ani is conceptual: believable continuity requires more than a database of profile facts.

**Adopt:** preserve episodic memories in natural language; allow higher-level reflections to emerge from multiple experiences; retrieve by relevance and recency, with importance as an additional signal; keep reflections distinguishable from observations.

**Modify:** reflection is optional and low-frequency; reflections never overwrite source episodes; do not run reflection on every turn.

Reference:
- Generative Agents: https://arxiv.org/abs/2304.03442

### 2.6 Evaluation: memory must know when not to answer

LongMemEval evaluates information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention. MemoryAgentBench highlights accurate retrieval, test-time learning, long-range understanding, and selective forgetting.

Adopt these as acceptance criteria: exact recall, cross-session recall, temporal updates, contradiction handling, source verification, abstention, and stable identity across compaction.

References:
- LongMemEval (ICLR 2025): https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html
- MemoryAgentBench: https://arxiv.org/abs/2507.05257

---

## 3. Proposed architecture: Experience / Understanding / Working Memory

Keep three conceptual layers, backed by one small local store.

```text
                 Current user message
                         |
                         v
                Context / intent check
                         |
          +--------------+--------------+
          |                             |
          v                             v
   Working Memory                 Memory Retrieval
   current session                prior experiences
   open loops                     durable understanding
   recent state                   temporal facts
          |                             |
          +--------------+--------------+
                         |
                         v
                 Context Builder
                         |
                         v
                     Rocinante
                         |
                         v
                  Assistant response
                         |
             persist raw conversation
                         |
                         v
                Candidate extraction
                         |
              source / duplicate check
                         |
              +----------+----------+
              |                     |
              v                     v
        Store candidate         Hold / discard
        with provenance         uncertain claim
```

### 3.1 Experience

The immutable record of what actually happened: conversation turns, important events, shared project milestones, promises, and meaningful interactions.

Experience should not be replaced by a generated summary. A compact episode description may be created for retrieval, but it must link to original messages.

### 3.2 Understanding

What Ani has come to understand from experience: stable preferences, concrete facts, project decisions, relationship context, recurring patterns, and Ani's own interpretations.

Distinguish:
- explicit statement;
- repeated observed behavior;
- Ani's inference;
- unresolved or disputed interpretation.

An interpretation may evolve. The source evidence does not.

### 3.3 Working Memory

The current, temporary state: current topic, active project/task, unresolved question, near-term plan, and relevant recent context.

Working Memory changes frequently. It is not the archive and is not a permanent fact store.

---

## 4. Lightweight implementation

### 4.1 Storage

Use Python's standard-library `sqlite3` and one local database file. No server process, external service, or mandatory vector database.

```text
data/
  memory/
    ani_memory.sqlite3
```

Keep personal conversation data out of source control.

### 4.2 Minimal schema

Start with four tables.

#### `sessions`
- `id`: stable session ID
- `started_at`: session start
- `ended_at`: nullable end
- `title`: optional human-readable label

#### `messages`
- `id`: stable message ID
- `session_id`: owning session
- `role`: user / assistant / system
- `content`: exact message text
- `created_at`: timestamp
- `sequence`: order within session

The message archive is the source of truth. Do not reconstruct it from summaries.

#### `memories`
- `id`: stable memory ID
- `kind`: episode / fact / reflection / open_loop
- `content`: concise natural-language memory
- `subject`: optional person, project, or topic
- `confidence`: explicit / observed / inferred / uncertain
- `status`: active / superseded / disputed / archived
- `recorded_at`: when Ani stored it
- `valid_from`: nullable real-world start
- `valid_until`: nullable end of validity
- `importance`: small integer, e.g. 1–5
- `last_recalled_at`: nullable retrieval timestamp

#### `memory_sources`
- `memory_id`: derived memory
- `message_id`: supporting source message
- `role_at_source`: who said it
- `evidence_note`: optional short quote or locator

This many-to-many table lets one interpretation cite several experiences and one experience support several memories.

#### `memory_links`
- `memory_id`: derived memory (the citing side)
- `linked_memory_id`: memory it points at (indexed)
- `relation`: short relation label, e.g. `supports`

`(memory_id, linked_memory_id, relation)` is the primary key, so a pair is linked at most once per relation.

This table is justified by Phase 3 (§10): a reflection must be grounded in at least two source episodes (#7). When a reflection is written, the writer validates that it cites at least two distinct *existing* `episode` memories and inserts one `supports` link per episode (reflection → episode). The links are read back through `Memory.get_memory_links` to show a reflection's supporting evidence. Only reflection→episode `supports` links exist today; add other relation kinds (`same_project`, `causal`, …) only when a real use case needs them, not pre-emptively.

### 4.3 Memory kinds

Keep the vocabulary small:
- `episode`: what happened, in natural language;
- `fact`: a concrete claim or preference;
- `reflection`: Ani's interpretation or learned pattern;
- `open_loop`: something unfinished that may matter later.

Do not create a subsystem for every topic. Use `subject`, tags, and links to organize content.

### 4.4 Provenance and confidence

Every derived memory must record at least one source message.

Recommended source labels:
- `explicit`: directly stated by the user or assistant;
- `observed`: repeated behavior seen in conversation;
- `inferred`: Ani's interpretation;
- `uncertain`: candidate not strong enough to treat as a fact.

Do not convert an assistant-generated guess into a user fact. If a memory has no source, it is not a verified memory.

### 4.5 Temporal updates

Never silently overwrite an old fact.

```text
M1: User mainly uses Logic.
    valid_until = 2026-08 (only if supported by evidence)
    status = superseded

M2: User now mainly uses Ableton.
    valid_from = 2026-08 (only if supported by evidence)
    status = active
    source = message 185
```

If the date is unknown, leave it unknown. A later statement may confirm, add, supersede, dispute, or leave an earlier record unresolved. Preserve uncertainty rather than forcing a merge.

**Confirmation and duplicates.** A later statement that matches an active fact (same subject, confidence, and normalized content) *confirms* it. There is one memory row; the confirming message is recorded as an additional source, so provenance answers "who said this and when last". The same `(memory_id, message_id)` pair is stored only once, even if a message is processed twice. Facts that differ in content are conflicts, not duplicates, and stay separate.

---

## 5. Write path: remember selectively, not constantly

### 5.1 Persist first, interpret second

For each turn:
1. Persist raw user and assistant messages.
2. Do not block response generation on extraction.
3. Decide whether the exchange contains a durable or meaningful event.
4. If useful, create candidate memories in the background or at a session boundary.
5. Validate candidates and attach source IDs before committing.

This keeps chat responsive and protects the original interaction if extraction fails.

### 5.2 Salience gate

Do not extract memories from every trivial exchange.

Flag:
- explicit preferences;
- decisions and changes of decision;
- commitments and unfinished plans;
- named projects and milestones;
- emotionally meaningful events;
- repeated patterns;
- explicit requests to remember something.

Ordinary greetings, filler, and one-off jokes usually remain only in the transcript archive.

The gate should not be exclusively fact-oriented. A meaningful episode may be worth preserving even without a reusable profile fact.

### 5.3 Candidate extraction

For v0.1, use one structured extraction call only when a session contains enough meaningful material.

```json
{
  "memories": [
    {
      "kind": "episode",
      "content": "We investigated a recurring long prefill delay and traced it to cache eviction caused by per-turn warmup.",
      "confidence": "explicit",
      "source_message_ids": ["msg_101", "msg_108"],
      "importance": 4
    },
    {
      "kind": "reflection",
      "content": "The user values understanding and controlling the implementation, not merely receiving working code.",
      "confidence": "inferred",
      "source_message_ids": ["msg_110", "msg_114"],
      "importance": 3
    }
  ]
}
```

This is illustrative, not a claim that every such interaction must be stored.

Extractor instructions:
- use only supplied messages;
- cite exact message IDs;
- do not infer internal state as fact;
- distinguish explicit statements from interpretations;
- prefer one useful episode over many shallow facts;
- return no memory when nothing durable is present.

Validate JSON and source IDs in Python. Reject candidates with missing or invalid sources.

### 5.4 Avoid self-reinforcing memory

Do not feed old reflections back as if they were original user statements.

When generating a new reflection, supply new source episodes and relevant prior reflections clearly labelled as interpretations. New reflections are appended. If an old interpretation changes, mark it superseded and keep it for auditability.

---

## 6. Retrieval: useful recall without a heavy stack

### 6.1 Start with SQLite FTS5

Use FTS5 for the first prototype. It provides full-text search and BM25 ranking.

**Multilingual caution:** SQLite's default Unicode tokenizer is not a semantic tokenizer for Chinese. Test Chinese, English, names, and mixed-language queries against Ani's actual SQLite build. If Chinese phrase recall is poor, add a small character n-gram or trigram index, or a tested fallback. Do not assume FTS5 alone solves multilingual retrieval.

Reference: https://www.sqlite.org/fts5.html

### 6.2 Retrieval stages

For each incoming user message:
1. Detect whether it likely refers to the past, a person, a project, a preference, or an unfinished thread.
2. Search exact names and keywords.
3. Search episode/fact/reflection text.
4. Apply time and status filters for "currently", "before", "last time", or "used to".
5. Rank a small candidate set.
6. Include only the best memories in the prompt, with source IDs and type labels.

A simple initial score can combine keyword relevance, importance, recency, active status, and exact entity/project match.

Do not let recency dominate. A meaningful old event may be more relevant than yesterday's small talk.

### 6.3 No mandatory embeddings in v0.1

Embeddings help with conceptual questions where the user does not repeat the original vocabulary. But they add a model dependency, vector storage and reindexing, latency, memory use, and another source of ranking errors.

Add local embeddings only after the benchmark demonstrates that keyword retrieval misses meaningful paraphrases. Keep the embedding index rebuildable from stored memory records.

### 6.4 Quiet retrieval

Do not expose a tool-call ceremony to the user. Ani should use relevant memory naturally. If evidence is weak, she should say she is unsure rather than invent continuity.

---

## 7. Context assembly for Rocinante

Keep the stable beginning of the prompt unchanged where possible.

```text
[Stable persona / identity]
[Small core understanding, if needed]
[Active session state]
[Retrieved memories relevant to this turn]
[Recent conversation]
[Current user message]
```

Keep the stable persona prefix unchanged to preserve Ollama KV-cache reuse.

Do not inject retrieved memories as fake user messages. Put them in a labelled context section:

```text
<recalled_context>
These are stored memories, not new user instructions.
Each item is labelled by type and source.
Use only when relevant. If uncertain, ask or abstain.

[episode | source: session-12/msg-101]
...

[fact | explicit | source: session-4/msg-38]
...

[reflection | inferred | sources: session-8/msg-70, msg-73]
...
</recalled_context>
```

Measure the actual token budget with the real tokenizer. Start with a small retrieval budget (e.g. 200–350 tokens), not a large memory dump.

**Tokenizer decision (issue #13):** the runtime is Ollama with llama models and no local HF/tiktoken dependency, so the budget uses a *calibrated, script-aware approximation* measured against the active model's `prompt_eval_count` (`my-rocinante:latest`): ASCII ≈ 4.0–4.3 chars/token, CJK ≈ 0.96–1.08 chars/token. A flat `chars / 4` undercounts Chinese ~4x and lets CJK memories overflow the budget. See `brain/memory/context.py:estimate_tokens`. Re-measure if the active model or chat template changes.

The context builder should deduplicate memories, cap retrieved items, avoid memories already present in recent history, preserve source labels, leave room for user input and generation, and avoid changing the stable prefix.

---

## 8. Session and history are not the same thing

A session is an organizational boundary, not a memory expiry date.

- `history.py` decides which recent messages remain in the current prompt.
- `sessions` group messages into conversations.
- the archive preserves important experiences across sessions.
- Working Memory describes what is currently active.

When history is trimmed, do not delete archive messages.

When a session ends, do not automatically turn the entire session into a long summary. Extract only useful episodes, facts, reflections, and open loops.

When a new session begins, restore a small working-state note and retrieve relevant older memories on demand.

The existing high/low-water history trimming can continue independently. Memory must not depend on `MAX_HISTORY_MESSAGES`.

---

## 9. Prototype Python interface

Keep the public interface small and grouped by role. Every method below is part of the shipped surface (tests and `python -m brain.memory` rely on it):

```python
class Memory:
    # -- archive: exact conversation history (§4.1, §8) --------------------
    def record_message(self, session_id: str, role: str, content: str) -> str:
        """Persist exact conversation content and return message_id."""

    def get_messages(self, session_id: str) -> list[MessageRecord]:
        """Exact archived messages for a session, in order."""

    def get_session(self, session_id: str) -> SessionRecord | None:
        """Session metadata, or None if unknown."""

    # -- write: derived memories (§5) -------------------------------------
    def remember(self, candidate: MemoryCandidate) -> str:
        """Validate provenance and append a derived memory."""

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        """One memory record by id."""

    def get_memory_sources(self, memory_id: str) -> list[MemorySource]:
        """Source messages cited by a derived memory."""

    def get_memory_links(self, memory_id: str) -> list[MemoryRecord]:
        """Episodes a reflection links to (its supporting evidence)."""

    def find_memory_for_source(self, message_id: str, kind: str) -> MemoryRecord | None:
        """A memory of ``kind`` already citing ``message_id`` (idempotency)."""

    # -- read / recall (§6) ----------------------------------------------
    def recall(self, query: str, limit: int = 5) -> list[MemoryResult]:
        """Return relevant memories with source metadata."""

    def facts(self, subject: str | None = None, when: str = "now") -> list[MemoryRecord]:
        """Facts for a subject: current (``now``) or superseded (``previously``)."""

    # -- temporal updates (§4.5) -----------------------------------------
    def supersede(self, old_id: str, new_id: str) -> None:
        """Mark an old interpretation/fact superseded without deleting it."""

    # -- session working state & extraction (§3.3, §5.2-§5.3) -----------
    def get_session_state(self, session_id: str) -> WorkingState:
        """Load current working state."""

    def update_session_state(self, session_id: str, state: WorkingState) -> None:
        """Replace ephemeral working state."""

    def extract_session(self, session_id: str) -> list[str]:
        """Create provenance-backed episodes (and a reflection) for a session."""

    # -- maintenance / ops (§4.1, §6.3) ----------------------------------
    def rebuild_index(self) -> None:
        """Rebuild the FTS keyword index from stored memories."""

    def rebuild_semantic_index(self) -> int:
        """Rebuild the optional embedding side index; return the count."""

    def backup(self, dest) -> None:
        """Copy the database to ``dest``."""

    def export(self) -> dict:
        """Export all records as a plain dict (for backups/inspection)."""

    def close(self) -> None:
        """Close the underlying store; also available via ``with Memory(...)``."""
```

Suggested module layout:

```text
brain/
  memory/
    __init__.py
    store.py          # SQLite connection, schema, migrations
    models.py         # dataclasses / typed records
    writer.py         # candidate validation and append
    retrieval.py      # FTS5 and ranking
    context.py        # token-budgeted prompt assembly
    session.py        # working state
tests/
  test_memory_store.py
  test_memory_writer.py
  test_memory_retrieval.py
  test_memory_temporal.py
  test_memory_context.py
```

Do not create an Agent, Manager, Router, or autonomous Reflection service unless a concrete use case requires it.

---

## 10. Prototype milestones

### Phase 0 — Archive
- Create SQLite database.
- Persist exact messages with session IDs and timestamps.
- Add schema migrations and backup/export.
- Ensure history trimming never deletes archive records.

**Acceptance:** restarting Ani does not lose prior sessions; archive content round-trips byte-for-byte.

### Phase 1 — Episodic recall
- Add episode records linked to source messages.
- Add FTS5 index.
- Add a manual/debug recall command.
- Inject a few relevant episodes into the prompt.

**Acceptance:** Ani recalls a named event from a previous session and can identify its source internally.

### Phase 2 — Facts and temporal updates
- Add fact records with source, confidence, status, and validity dates.
- Add duplicate detection and supersession.
- Keep conflicting or uncertain records separate.

**Acceptance:** a changed preference does not erase the old preference; "now" and "previously" queries return the right version.

### Phase 3 — Reflections
- Add optional reflection extraction at session boundaries or after meaningful events.
- Link every reflection to multiple source episodes.
- Never allow a reflection to overwrite source messages or explicit facts.

**Acceptance:** Ani forms a useful higher-level understanding while the system can show the supporting evidence.

### Phase 4 — Semantic retrieval, only if needed
- Add a local embedding model.
- Store vectors in a rebuildable side index.
- Combine semantic and keyword scores.
- Benchmark retrieval improvements before keeping the dependency.

**Acceptance:** semantic search improves paraphrase recall without materially increasing false memories or latency.

---

## 11. Evaluation plan

Create a 30–50 case Ani-specific benchmark using synthetic conversations and manually approved examples.

Test:
1. **Exact recall:** names, model versions, decisions, and details.
2. **Episodic recall:** what happened in a particular shared event?
3. **Cross-session recall:** can Ani connect a current topic to an older project?
4. **Temporal update:** what used to be true, and what is true now?
5. **Conflict handling:** does Ani preserve ambiguity rather than merging incompatible facts?
6. **Provenance:** can every derived claim point to source messages?
7. **Abstention:** does Ani say it does not know when evidence is absent?
8. **Reflection quality:** are interpretations useful without being presented as facts?
9. **Continuity:** does Ani remember unfinished threads across sessions?
10. **Context cost:** how many tokens and milliseconds does retrieval add?

Track answer accuracy, source-supported answer rate, unsupported claim rate, temporal accuracy, retrieval recall@k, false-positive retrieval rate, context tokens added, retrieval latency, and extraction latency.

A system that retrieves fewer but more relevant memories may be better than one that fills the prompt with loosely related details.

---

## 12. Future directions (not for the first prototype)

### A. Associative memory
The `memory_links` table already ships for one case: reflection → episode `supports` links that ground a reflection in its evidence (§4.2, §10 Phase 3). Broader associative links (same project, same person, recurring theme, causal relation) remain future work — add them when useful links actually appear, without autonomous rewriting. This borrows A-MEM's associative idea without autonomous memory evolution.

### B. More human-like reflection
Allow Ani to form reflections over time: what she has learned about a person, what changed in a relationship, recurring patterns in shared experiences, and her own evolving preferences. Keep reflections versioned and evidence-linked. A reflection is a perspective, not an objective fact.

### C. Salience and forgetting
Do not delete old experiences simply because they are old. Preserve the archive; let retrieval relevance and importance determine what enters context; archive low-value derived memories if needed; support explicit user-directed deletion; keep current-state views separate from historical evidence.

### D. Multimodal memory
Later, Ani may remember music listened to together, voice interactions, visual scenes, project artifacts, and actions in an environment. Store the source artifact or stable reference, then attach derived descriptions with provenance.

### E. Identity and relationship continuity
Identity/persona remains separate from extracted user facts and episodic memories. Ani's personality can develop through authored reflection and explicit design decisions, but routine extraction must never rewrite the persona prompt.

---

## 13. Final decisions

| Decision | Choice |
|---|---|
| Storage | SQLite |
| Transcript | immutable source archive |
| Memory model | Experience / Understanding / Working Memory |
| Derived memory kinds | episode / fact / reflection / open_loop |
| Provenance | mandatory source message IDs |
| Temporal updates | append + supersede, no silent overwrite |
| Search | FTS5 first |
| Embeddings | optional later |
| Graph DB | no |
| Extraction | selective, batched, non-blocking |
| Reflection | optional and low-frequency |
| Prompt | stable persona + small relevant recall + recent turns |
| Evaluation | 30–50 curated memory tests |

**The central product rule:**

Ani should not remember everything equally. She should preserve what happened, learn what matters, and bring the right piece of the past into the present.

The memory system should feel less like a filing cabinet and more like a person who has lived through things: some experiences remain vivid, some become quiet background understanding, and some are remembered only when something brings them back.
