# MEMORY_ARCHITECTURE.md

# Ani Memory Architecture

**From Experience to Understanding, From Understanding to Growth**

- Status: Architecture Proposal
- Scope: Ani Memory
- Direction: Growing Individual → Continuous Life
- Core decisions:
  - Experience and Understanding are equally important.
  - Long-term preferences emerge gradually from accumulated evidence.
  - Memory is selective in activation and consolidation, while preserving historical traceability.

---

## 1. Vision

Ani Memory is not merely a conversation archive, a user profile, or a retrieval-augmented generation system.

It is the cognitive foundation through which Ani accumulates experience, develops understanding, maintains continuity, and gradually changes.

The fundamental idea is:

> Ani should remember what happened, understand what it means, and be able to revise that understanding through future experience.

Memory exists to support the development of an individual, not simply to provide more context to a language model.

### 1.1 Architectural direction

The long-term direction has two stages:

**Stage B: Growing Individual**

Ani develops a relatively continuous identity through experience, reflection, beliefs, preferences, and relationships.

**Stage C: Continuous Life**

Ani integrates conversations, perception, actions, environmental feedback, and their consequences into one continuous history.

Stage C extends the sources of experience. It does not require replacing the fundamental Memory architecture.

### 1.2 Core principles

1. Experience and Understanding are both first-class memory concepts.
2. Historical experience and current understanding must not be confused.
3. Understanding can evolve, but its evidence and history must remain traceable.
4. Long-term preferences emerge gradually rather than from isolated interactions.
5. Not every experience deserves permanent active attention.
6. Forgetting from active memory does not necessarily mean deleting historical records.
7. Retrieval should be contextual and selective, not indiscriminate.
8. Memory must remain independent of specific models, prompts, and interfaces.
9. Complexity should be introduced only when a real capability requires it.

---

## 2. The Cognitive Model

Ani Memory consists of three fundamental concepts:

```text
                ┌─────────────────────┐
                │    Working State    │
                │  What matters now?  │
                └──────────┬──────────┘
                           │
                           ▼
┌──────────────────┐   ┌──────────────────┐
│    Experience    │──▶│   Understanding  │
│  What happened?  │   │  What does it    │
│                  │   │  mean to me?     │
└────────┬─────────┘   └────────┬─────────┘
         │                      │
         │                      │
         └──────────┬───────────┘
                    ▼
           ┌────────────────┐
           │    Learning    │
           │  Revise and    │
           │  consolidate   │
           └────────────────┘
```

These concepts have different lifetimes and responsibilities.

### 2.1 Experience

Experience records what happened.

Examples:

- A conversation with the user.
- An observation from the environment.
- An action performed by Ani.
- An outcome following an action.
- A discovery or a meaningful event.

Experience is historical evidence.

Its essential properties:

- Append-oriented.
- Timestamped.
- Traceable to its source.
- Not silently overwritten.
- Potentially useful for future reinterpretation.

An experience does not automatically become a stable fact or belief.

For example:

A user says they enjoy a particular song.

This is initially an observed statement, not proof of a permanent preference.

### 2.2 Understanding

Understanding represents what Ani currently believes, knows, prefers, or considers meaningful.

It includes:

- Facts
- Beliefs
- Preferences
- Goals
- Reflections
- Self-understanding
- Understanding of other entities
- Relationship understanding

Understanding is not a transcript of experience.

It is Ani's current interpretation of accumulated evidence.

For example:

```text
Experience:
The user repeatedly listens to a particular artist.

Understanding:
The user appears to enjoy this artist's guitar production.

Evidence:
Experience #102
Experience #148
Experience #203

Confidence:
0.82
```

Understanding can change as new evidence arrives.

However, changing an understanding must not erase the historical record of how it developed.

### 2.3 Working State

Working State represents what matters at the current moment.

Examples:

- Current conversation topic.
- Current attention.
- Active goals.
- Unfinished tasks.
- Temporary emotional state.
- Current plans.
- Relevant recent context.

Working State is volatile.

It should not become a permanent memory merely because it appeared in a prompt.

Its purpose is to maintain continuity across the current activity, not to accumulate an unlimited history.

---

## 3. Experience and Understanding Are Equally Important

**Decision Q1: Both**

Ani preserves both historical experience and current understanding.

Neither should replace the other.

### 3.1 Why experience alone is insufficient

An experience-only system must repeatedly reconstruct its understanding from historical records.

This makes it difficult to maintain a stable identity and expensive to retrieve relevant information.

### 3.2 Why understanding alone is insufficient

An understanding-only system risks losing the experiences that explain why it believes something.

Without historical evidence, Ani cannot reliably:

- Explain why an understanding exists.
- Distinguish observation from inference.
- Reconsider an earlier conclusion.
- Learn from a contradiction.
- Reconstruct meaningful shared history.

### 3.3 The two-sided model

```text
Experience                         Understanding
──────────                         ────────────
Historical                         Current
Concrete                           Abstract
Evidence                           Interpretation
Append-oriented                    Versioned
Cannot silently change             Can evolve
Potentially extensive              Selectively maintained
```

The relationship is bidirectional in interpretation:

- Experience contributes evidence to Understanding.
- Understanding determines which experiences become relevant.
- New evidence can revise existing Understanding.
- Old Understanding remains historically traceable.

Understanding must never be treated as an unquestionable summary of the past.

---

## 4. Memory Layers

The architecture uses four logical layers.

These are conceptual boundaries, not instructions to create four independent databases.

### L0. Working State

Purpose: Maintain immediate continuity.

Contains:

- Current attention.
- Temporary context.
- Active goals.
- Recent events.
- Pending decisions.

Characteristics:

- Short-lived.
- Frequently updated.
- Small context budget.
- Not necessarily durable.

### L1. Experience Archive

Purpose: Preserve historical evidence.

Contains:

- Conversations.
- Observations.
- Actions.
- Outcomes.
- Meaningful events.

Characteristics:

- Append-oriented.
- Timestamped.
- Source-traceable.
- Selectively indexed.
- Available for future reinterpretation.

### L2. Understanding

Purpose: Maintain Ani's current knowledge and interpretations.

Contains:

- Facts.
- Beliefs.
- Preferences.
- Goals.
- Reflections.
- Entity understanding.

Characteristics:

- Versioned.
- Evidence-backed.
- Confidence-aware.
- Revisable.
- Consolidated over time.

### L3. Self and World Model

Purpose: Organize Understanding into meaningful perspectives.

Logical perspectives:

- Self Model: What Ani understands about herself.
- User Model: What Ani understands about the user.
- Relationship Model: What Ani understands about their relationship.
- World Model: What Ani understands about the external world.

These are perspectives over Understanding, not necessarily independent storage systems.

For example:

A recurring shared activity may contribute to:

- User Model: an observed interest.
- Relationship Model: a shared experience.
- Self Model: an emerging preference of Ani.

One experience can therefore influence multiple perspectives without duplicating the original evidence.

---

## 5. Learning and Preference Formation

**Decision Q2: Gradual**

Ani should develop long-term preferences through accumulated experience.

A single experience may influence her immediate interests, but should not automatically redefine her long-term identity.

### 5.1 Short-term interest versus long-term preference

Distinguish two timescales:

**Short-term interest**

- Can change quickly.
- Responds to novelty and recent experiences.
- May be exploratory or temporary.
- Does not require strong evidence.

**Long-term preference**

- Develops through repeated experience.
- Should be supported by multiple observations or choices.
- Changes when sufficient new evidence accumulates.
- Should not be overwritten by a single interaction.

Example:

```text
One exposure to African music
           │
           ▼
Temporary curiosity
           │
           ▼
Repeated listening
           │
           ▼
Active exploration
           │
           ▼
Consistent positive evaluation
           │
           ▼
Possible long-term preference
```

The important distinction is not simply how often something happens.

Ani should also consider:

- Whether she actively chooses it.
- Whether she returns to it without prompting.
- Whether she explores related material.
- Whether her evaluation remains positive.
- Whether the preference persists over time.

### 5.2 Preference development

A preference should have an evidence history.

Conceptually:

```text
Preference
├── current_value
├── confidence
├── timescale
├── supporting_experiences
├── contradicting_experiences
├── first_observed
└── last_updated
```

A preference can be:

- Emerging
- Established
- Weakening
- Uncertain
- Superseded

These are conceptual states. They should not become a complicated state machine before the implementation needs them.

### 5.3 Avoid false identity formation

The following should not automatically become permanent identity:

- A single model-generated statement.
- A temporary emotional reaction.
- A preference suggested by the user.
- A behavior caused by prompt instructions.
- A conclusion with insufficient evidence.

Ani must be able to distinguish:

"I said I liked it."

"I repeatedly chose it."

"I currently believe I like it."

These statements have different evidential meanings.

---

## 6. Selective Memory and Forgetting

**Decision Q3: Selective**

Ani should preserve meaningful history without keeping every experience equally active.

The key distinction is:

> Historical preservation is not the same as permanent cognitive attention.

### 6.1 Three levels of memory availability

**Active**

Frequently useful information.

Examples:

- Current goals.
- Important identity information.
- Stable preferences.
- Current relationship context.

**Dormant**

Information that remains available but is not routinely injected into context.

Examples:

- Older conversations.
- Past projects.
- Previous interests.
- Resolved events.

**Archived**

Historical records retained primarily for provenance and future reconstruction.

Examples:

- Low-value conversational details.
- Redundant experiences.
- Events that no longer affect current understanding.

These are logical availability levels, not necessarily database tables.

### 6.2 Selective consolidation

Not every experience should become a permanent Understanding.

An experience may be:

1. Retained as historical evidence.
2. Used to update an existing Understanding.
3. Combined with similar experiences.
4. Marked as redundant or low-value.
5. Left unprocessed until more evidence becomes available.

### 6.3 Forgetting is not deletion

The default policy is:

- Preserve original historical records when practical.
- Reduce the active prominence of low-value information.
- Consolidate repetitive experiences.
- Keep provenance when creating abstract Understanding.
- Avoid repeatedly injecting dormant memories.

Physical deletion is a separate storage-retention decision, not the default meaning of forgetting.

### 6.4 Avoid indiscriminate summarization

Compression must not destroy distinctions that may matter later.

For example:

"User likes music" is a poor replacement for several distinct experiences about musical taste.

A good consolidation should preserve meaningful structure:

- Which music?
- What aspect was appreciated?
- In what context?
- Was it explicitly stated or inferred?
- Has the preference changed?

The goal is not the shortest possible memory.

The goal is to preserve the information needed for future understanding.

---

## 7. Learning Cycle

Memory should participate in a continuous learning cycle.

```text
       ┌────────────┐
       │  Perceive  │
       └─────┬──────┘
             ▼
       ┌────────────┐
       │   Encode   │
       └─────┬──────┘
             ▼
       ┌────────────┐
       │ Interpret  │
       └─────┬──────┘
             ▼
       ┌────────────┐
       │  Evaluate  │
       └─────┬──────┘
             ▼
       ┌────────────┐
       │   Update   │
       └─────┬──────┘
             ▼
       ┌────────────┐
       │Consolidate │
       └─────┬──────┘
             │
             └──────────▶ Future experience
```

### 7.1 Perceive

Receive information from available sources.

Initially:

- User messages.
- Assistant actions.
- Conversation outcomes.

Eventually:

- Audio.
- Visual perception.
- Environment.
- Physical or simulated actions.

### 7.2 Encode

Record meaningful events as Experience.

The recording process should preserve:

- What happened.
- When it happened.
- Who or what was involved.
- Where the information came from.

### 7.3 Interpret

Determine whether an experience provides evidence for existing Understanding or suggests something new.

### 7.4 Evaluate

Evaluate:

- Reliability.
- Relevance.
- Novelty.
- Repetition.
- Contradiction.
- Confidence.

### 7.5 Update

Revise Understanding when the evidence justifies it.

Updates should preserve historical versions and their evidence.

### 7.6 Consolidate

Periodically:

- Merge redundant interpretations.
- Identify recurring patterns.
- Reduce the prominence of obsolete information.
- Strengthen or weaken preferences.
- Create reflections.
- Reorganize relevant knowledge.

Consolidation should be selective and explainable.

---

## 8. Context Activation

Memory is not responsible for dumping information into a prompt.

Its responsibility is to determine:

**Which parts of Ani's past are relevant to the present situation?**

The conceptual flow:

```text
Current Input
     │
     ▼
Working State
     │
     ▼
Direct Activation
     │
     ├── Relevant Understanding
     └── Active Goals
     │
     ▼
Associative Recall
     │
     ├── Related Experiences
     ├── User / Relationship Context
     └── Relevant Self Model
     │
     ▼
Relevance Evaluation
     │
     ▼
Context Package
     │
     ▼
Prompt Adapter
```

### 8.1 Direct activation

Retrieve information directly relevant to the current situation.

Examples:

- Current task.
- Explicit user identity information.
- Active goals.
- Stable preferences relevant to the conversation.

### 8.2 Associative recall

Retrieve historical experiences related to the current context.

Examples:

- Previous conversations about a project.
- Similar past decisions.
- Shared experiences.
- Evidence supporting or contradicting an understanding.

### 8.3 Relevance evaluation

Candidate memories should be evaluated using:

- Semantic relevance.
- Recency.
- Importance.
- Confidence.
- Relationship to current goals.
- Whether the information is already available.

Retrieval should have a strict context budget.

More retrieved information does not automatically mean better understanding.

### 8.4 Context Package

The output of Memory activation should be a structured package of relevant information, not a prompt string.

Conceptually:

```python
ContextPackage(
    current_state=...,
    relevant_understanding=...,
    relevant_experiences=...,
    active_goals=...,
)
```

The Prompt Adapter decides how to express this information to a particular model.

Memory must not depend on the model's chat template.

---

## 9. Logical Data Model

The architecture distinguishes historical records from current interpretations.

The following structures describe logical concepts. They are not a requirement to create one database table per object.

### 9.1 Experience

```python
Experience(
    id=...,
    type="conversation",
    timestamp=...,
    actor=...,
    context=...,
    content=...,
    source=...,
    related_entities=...,
)
```

Possible experience types:

- conversation
- observation
- action
- outcome
- discovery

The type system should remain extensible.

### 9.2 Understanding

```python
Understanding(
    id=...,
    subject=...,
    predicate=...,
    value=...,
    kind="fact",
    origin="observed",
    confidence=...,
    status="active",
    valid_from=...,
    valid_until=...,
    source_ids=[...],
)
```

Possible kinds:

- fact
- belief
- preference
- goal
- reflection

Possible origins:

- explicit
- observed
- inferred
- hypothesized

The distinction between origin and confidence is important.

An explicit statement can be accurately recorded while still being uncertain as a statement about a person's permanent behavior.

### 9.3 Versioning

When an Understanding changes:

- Preserve the previous version.
- Record the new interpretation.
- Link both to their evidence.
- Record when the change occurred.
- Distinguish the time a claim was valid from the time Ani learned it.

A new Understanding may supersede an old one without erasing it.

### 9.4 Entity identity

Entities should have stable internal identities.

For example, the user should not be represented only by whichever display name appeared in a conversation.

Names, aliases, preferred forms of address, and uncertain identity claims should remain distinguishable.

The system must not merge conflicting identity claims without sufficient evidence.

---

## 10. Architectural Boundaries

Memory should be a domain capability, not a collection of model-specific prompt tricks.

Logical module responsibilities:

| Component     | Responsibility                          |
| ------------- | --------------------------------------- |
| Experience    | Historical event representation         |
| Understanding | Current interpretations and knowledge   |
| State         | Temporary cognitive state               |
| Learning      | Evidence evaluation and updates         |
| Retrieval     | Finding relevant historical information |
| Consolidation | Long-term integration and revision      |
| Activation    | Selecting relevant context              |
| Store         | Persistence and queries                 |

These are conceptual responsibilities, not a mandate to create all these files immediately.

### 10.1 Dependency direction

```text
              Runtime
                 │
                 ▼
              Memory API
                 │
       ┌─────────┼─────────┐
       ▼         ▼         ▼
   Experience Understanding State
       │         │         │
       └─────────┼─────────┘
                 ▼
                Store

Prompt Adapter ───────▶ Memory API
Session ──────────────▶ Memory API
```

Rules:

- Memory does not depend on Chat, TTS, or a specific model.
- Memory does not own prompt construction.
- Memory does not own conversation rendering.
- Prompt Adapter consumes Memory outputs.
- Session can provide experiences to Memory.
- Relationship retains its own domain logic.
- Memory can support Relationship with historical evidence and Understanding.

### 10.2 Output safety

Internal memory representations must never accidentally become user-facing assistant output.

The system must distinguish:

- Internal context.
- Model-generated content.
- User-facing content.

Output filtering is a runtime safety boundary, not a substitute for correct prompt construction.

Internal tags and structured payloads must not leak into speech, conversation history, or archived assistant responses.

---

## 11. Storage Strategy

The initial implementation should remain lightweight.

### 11.1 Primary storage

Keep SQLite as the primary persistence layer.

Continue with the existing database foundation:

- `sessions`
- `messages`
- `memories`
- `memory_sources`

Do not introduce a separate database for each cognitive layer.

### 11.2 Retrieval

Initial retrieval:

- SQLite queries.
- FTS5.
- Lightweight keyword normalization.
- Explicit relevance thresholds.
- Provenance-aware retrieval.

Chinese retrieval requires special attention because tokenization and keyword matching differ from English.

Possible incremental improvements:

- Chinese segmentation.
- Trigram fallback.
- Alias normalization.
- Stop-word filtering.
- Query expansion where justified.

Vector search, graph databases, and rerankers are not initial requirements.

They should only be introduced when measurable retrieval limitations justify them.

### 11.3 Persistence location

Keep persistent Memory data in the project-level data directory:

`data/memory/ani_memory.sqlite3`

Memory implementation belongs under:

`nacremancer/memory/`

The database is runtime data, not source code.

---

## 12. Execution Model

Memory should support two processing speeds.

### Fast Path

Runs during normal interaction.

Responsibilities:

- Record experiences.
- Maintain Working State.
- Recognize explicit information where reliable.
- Update immediate context.
- Avoid unnecessary model calls.

Fast Path should be predictable and inexpensive.

### Slow Path

Runs asynchronously or at appropriate consolidation boundaries.

Responsibilities:

- Extract candidate Understanding.
- Compare new and existing evidence.
- Detect contradictions.
- Identify recurring patterns.
- Update long-term preferences.
- Consolidate historical experiences.
- Generate reflections when useful.

Slow Path should not block normal conversation.

Not every message needs a full interpretation cycle.

---

## 13. Evolution Roadmap

### Phase I: Growing Individual

Focus: Establish the distinction between Experience and Understanding.

Capabilities:

- Reliable experience recording.
- Explicit fact extraction.
- Evidence-backed Understanding.
- Versioned updates.
- Basic Self, User, and Relationship perspectives.
- Selective Context Activation.
- Basic consolidation.

Acceptance criteria:

- Ani can remember meaningful past experiences.
- Ani can distinguish what happened from what she believes.
- Ani can explain the evidence behind an understanding.
- Ani can correct an earlier understanding.
- Ani can recall relevant information without dumping the entire archive.

### Phase II: Active Individual

Focus: Develop continuity beyond reactive conversation.

Capabilities:

- Persistent goals.
- Unfinished intentions.
- Long-term interests.
- Gradual preference development.
- Reflection and self-evaluation.
- Behavior adjustment based on outcomes.

Acceptance criteria:

- Ani can continue meaningful activities across sessions.
- Ani can develop interests without requiring constant user instruction.
- Ani can revise strategies after observing outcomes.
- Ani can maintain a recognizable but evolving identity.

### Phase III: Continuous Life

Focus: Integrate multiple sources of experience.

Capabilities:

- Audio and visual perception.
- Environmental observations.
- Actions and outcomes.
- Cross-modal Experience.
- Perception → Prediction → Action → Observation → Learning.

Acceptance criteria:

- Ani's historical experience is no longer limited to conversation.
- She can connect perception, action, and consequences.
- Her understanding of herself and the world develops through continuous interaction.

---

## 14. Non-Goals and Architectural Restraint

The following are explicitly not initial requirements:

- A vector database.
- A graph database.
- A multi-agent memory architecture.
- An independent LLM for every memory operation.
- A complex memory orchestration framework.
- A large collection of specialized memory tables.
- Automatic summarization of every conversation.
- Unlimited prompt injection.
- A fully autonomous personality simulator.

Do not build infrastructure merely because a future stage might use it.

The architecture should make future growth possible without forcing future complexity into the present.

---

## 15. Architectural Invariants

These constraints should guide future implementation and code review.

1. Experience and Understanding remain distinct.
2. Historical evidence is never silently overwritten.
3. Every important Understanding should have traceable provenance.
4. Inferences must not be presented as explicit facts.
5. Long-term preferences require accumulated evidence.
6. New evidence can revise old Understanding.
7. Dormant memory remains distinguishable from deleted memory.
8. Context activation is selective and budgeted.
9. Memory is independent of model and prompt implementation.
10. Relationship logic remains a separate domain responsibility.
11. Internal memory data must not leak into user-facing output.
12. New abstractions require a concrete use case.

---

## 16. Definition of Success

Ani Memory succeeds when Ani can:

- Remember what happened.
- Understand what those experiences mean.
- Distinguish evidence from interpretation.
- Recognize when her understanding is uncertain.
- Change her mind when new evidence warrants it.
- Develop preferences gradually.
- Preserve meaningful continuity across time.
- Recall the right experience in the right situation.
- Allow unimportant experiences to fade from active attention.
- Build a coherent history that can eventually include perception and action.

The ultimate goal is not to create a system that remembers everything.

It is to create a system that can **grow from what it has experienced**.

---

**End of Architecture Document**
