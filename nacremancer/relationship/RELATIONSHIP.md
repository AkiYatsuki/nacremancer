# Relationship Domain — Prototype Specification

**Status:** Grill complete; design decisions consolidated  
**Scope:** Ani's first lightweight relationship-model prototype  
**Implementation form:** Python domain module, called by Ani Runtime  
**Non-goal:** Replacing Ani's Runtime, introducing a new agent framework, or requiring MCP/tool calling

---

## 1. Purpose

Relationship is Ani's internal model for understanding how she relates to people and other agents, and how social relationships form and change over time.

It is **not** a user-specific affection variable, a contact list, or a gamified relationship score.

The first prototype supports one-to-one relationships between Ani and:

- human subjects;
- agent subjects.

Groups and group-level relationships are out of scope.

The user is not assigned a default relationship type. A relationship begins through meaningful interaction and develops through experience. A romantic relationship is possible, but is not assumed by Persona or by initialization.

## 2. Core conceptual model

Keep four concepts distinct:

1. **Ani's subjective relationship:** how Ani experiences and understands the target.
2. **Social relationship:** the type of relationship established between the parties, according to that type's formation policy.
3. **Other-attitude estimate:** Ani's fallible estimate of how the target regards Ani.
4. **Relationship history:** important changes and evidence references that explain how the current state came about.

These concepts may influence one another, but none may silently overwrite another.

### 2.1 Directionality

Relationship data is directional. `Ani → Alice` is Ani's view and record; it is not interchangeable with `Alice → Ani`.

The prototype stores Ani's own subjective state and Ani's estimate of the target's attitude. It does not claim direct access to another subject's inner state. An agent may explicitly communicate its own view, but that is stored as sourced evidence rather than assumed to be available automatically.

### 2.2 Multiple relationship types

A target may have several simultaneous relationship types with Ani, for example `friend` and `collaborator`. Relationship types are not mutually exclusive.

Each type defines its own formation policy. Do not apply one universal confirmation rule to every social relationship.

Examples:

- `friend`: may emerge from shared activities, repeated interaction, reciprocal initiative, mutual engagement, and accumulated experience. Explicitly saying "we are friends" is not required.
- `romantic_partner`: requires explicit confirmation from both parties.
- `spouse`: requires explicit mutual confirmation.

For behaviorally inferred relationships such as friendship, the model evaluates the overall evidence. There is no hard-coded rule such as "20 conversations means friend". A single friendly interaction or one-sided enthusiasm is not enough by itself to establish an ongoing friendship.

## 3. Subjective dimensions

Ani's subjective relationship state uses four dimensions:

| Dimension | Meaning | Range |
|---|---|---:|
| `familiarity` | How well Ani knows or recognizes the target through experience | `0.0..1.0` |
| `affinity` | Ani's positive or negative feeling toward the target | `-1.0..1.0` |
| `trust` | Ani's willingness to rely on the target / expectation of their reliability | `0.0..1.0` |
| `comfort` | How at ease Ani feels when interacting with the target | `0.0..1.0` |

### 3.1 Unknown is not neutral

A dimension may be `null` when Ani has insufficient evidence to estimate it. `0.0` is a known neutral/low point on that dimension's scale, not a substitute for unknown.

Do not initialize every dimension to zero merely to avoid nulls. The initial meaningful interaction may provide enough evidence to estimate some dimensions, while others remain unknown.

### 3.2 Do not treat dimensions as relationship type

A high affinity score does not automatically mean friendship or romantic interest. Trust is not affection; familiarity is not intimacy; comfort is not commitment.

The dimensions are compact state summaries for software use. The relationship's meaning remains grounded in interaction history and model interpretation.

## 4. Other-attitude estimation

Ani may estimate how the target regards her, but this must remain explicitly epistemic: it is Ani's belief, not the target's verified internal state.

Store the estimate separately from Ani's own subjective dimensions. It should include:

- a concise qualitative estimate (for example `positive`, `neutral`, `negative`, `uncertain`, or a type-specific description);
- confidence;
- evidence references;
- assessment time;
- optional expiry/staleness metadata.

Do not mirror Ani's `affinity` or other dimensions into the target's state. Do not infer reciprocity from Ani's own feelings.

When no evidence exists, use `unknown` / `null`, not a fabricated neutral estimate.

## 5. Relationship type registry and formation policies

Relationship types are defined in a declarative registry rather than hard-coded throughout the domain logic.

A type definition should minimally contain:

```yaml
id: friend
label: Friend
formation_policy: behavioral_inference
requires_mutual_explicit_confirmation: false
```

Another example:

```yaml
id: romantic_partner
label: Romantic partner
formation_policy: mutual_explicit_confirmation
requires_mutual_explicit_confirmation: true
```

The registry is extensible, but the LLM must not invent arbitrary type IDs or executable formation rules at runtime. Adding a type is a deliberate configuration/code change with validation.

The registry may later carry optional metadata such as allowed lifecycle transitions or whether a type is exclusive. Exclusivity is not assumed in this prototype unless explicitly declared for a particular type.

### 5.1 Subjective and social recognition

Do not use a single generic `acknowledged_type` field as the source of truth for every relationship type. It incorrectly suggests that friendship must be verbally confirmed.

Instead, represent:

- Ani's subjective/perceived types;
- social relationship assessments, each evaluated under its registered formation policy;
- the assessment basis and supporting evidence.

For example, a `friend` assessment may become `active` through behavioral evidence, while a `romantic_partner` assessment cannot become `active` until mutual explicit confirmation is evidenced.

For types that require mutual explicit confirmation, the evidence must show an affirmative expression from each party. These may occur in the same exchange, but they must be attributable to both parties. One party saying "we are together" is evidence of that party's view, not proof of mutual confirmation. The confirmation record should reference the evidence from both parties.

## 6. Lifecycle

Each relationship type/assessment has its own conservative lifecycle. This is important because multiple types can coexist: a friendship may become dormant while a collaboration remains active, or one type may end while another continues.

- `candidate`: evidence suggests this type may be forming, but its formation policy is not yet satisfied;
- `active`: the type is established and currently maintained;
- `dormant`: no meaningful interaction relevant to this type for a configurable period, without evidence that the relationship ended;
- `ended`: there is an explicit ending event or sufficiently strong evidence of termination.

Rules:

1. Inactivity alone must not mark a relationship `ended`.
2. The inactivity threshold for `dormant` is configuration, not a universal hard-coded number.
3. A dormant relationship can return to active when meaningful interaction resumes.
4. An ended relationship remains in history; do not erase or silently overwrite it.
5. A model may propose a lifecycle transition, but the domain validates the proposal and evidence before committing it.

Do not automatically decay familiarity, affinity, trust, or comfort merely because time passes. A stale estimate of the other party's current attitude may become less reliable over time, but that does not mean Ani's feelings automatically decay.

## 7. Identity and subjects

A subject is a person or an agent. The same real-world/agent subject may be encountered through multiple channels.

Use one stable internal `subject_id`, with channel-specific identifiers stored as aliases, for example:

```text
subject_id: subj_alice
kind: human
aliases:
  - platform: qq
    external_id: "..."
  - platform: voice
    external_id: "..."
```

Identity merging must not be performed from a matching display name or avatar alone. When identity is uncertain, keep identities separate until there is reliable evidence or explicit resolution.

Groups are not modeled as subjects in this prototype.

## 8. Creation and update lifecycle

### 8.1 Creation

Create a relationship record on the first meaningful direct interaction that provides relational evidence. Merely hearing a name, seeing a mention, or importing a contact does not create a relationship.

The exact operational definition of a meaningful interaction belongs to the Runtime's event boundary. It should not be turned into an arbitrary message-count threshold.

### 8.2 Update cadence

Do not update the relationship after every individual message. At a meaningful interaction boundary or session end, the model can review the accumulated interaction and propose a compact update.

### 8.3 Partial updates

The model proposes only dimensions or relationship assessments that have actually changed or gained evidence. Omitted fields remain unchanged.

The model provides a new estimate, not a numeric delta. The domain module validates bounds and evidence references, then commits the update.

Example proposal:

```json
{
  "subject_id": "subj_alice",
  "dimension_updates": {
    "trust": {
      "value": 0.72,
      "confidence": 0.78,
      "evidence_ids": ["event_019"]
    }
  },
  "relationship_assessments": [],
  "other_attitude_estimate": null,
  "reason": "Alice followed through on a commitment discussed earlier."
}
```

The exact wire schema may be tightened during implementation. It must not allow arbitrary SQL, direct database writes, or unvalidated mutation.

### 8.4 Validation

The Python domain module validates at least:

- subject exists and is an allowed kind;
- relationship type exists in the registry;
- numeric values fall within their configured ranges;
- `null` is accepted for unknown values;
- referenced Memory event IDs exist and are accessible;
- formation policy requirements are met;
- lifecycle transition is permitted;
- duplicate or stale updates do not corrupt the current state.

Invalid or unsupported proposals are rejected or ignored without changing persisted state. Do not guess missing values.

## 9. Evidence and Memory boundary

Memory owns interaction events and important experiences. Relationship owns the current relationship state and a lightweight history of meaningful state changes.

Relationship records reference Memory event IDs; they do not duplicate full conversations or store a second copy of the event archive.

A state-change record should include:

- timestamp;
- changed field(s) and previous/new values;
- evidence event IDs;
- update source (`model_proposal`, `explicit_confirmation`, or another controlled source);
- confidence/reason where applicable.

Keep only meaningful changes. Do not generate a permanent history entry for every message or every tiny numeric fluctuation.

## 10. Contradictory evidence and revision

New evidence does not automatically overwrite old evidence. Retain historical evidence and ask the model to reassess the current estimate using:

- source and reliability;
- timing and recency;
- context;
- consistency across interactions;
- whether the evidence is explicit or inferred.

The model may revise a current estimate, reduce confidence, or mark it unknown. The old assessment remains in the change history.

Do not use last-write-wins for social interpretation.

## 11. Proposed data model

The following is a conceptual starting point, not a requirement to adopt these exact class names:

```python
class Subject:
    id: str
    kind: Literal["human", "agent"]
    aliases: list[ChannelIdentity]

class RelationshipRecord:
    id: str
    owner_id: str                 # Ani
    target_subject_id: str
    created_at: datetime
    subjective_state: SubjectiveState
    perceived_types: list[RelationshipAssessment]
    social_types: list[RelationshipAssessment]
    other_attitude_estimate: AttitudeEstimate | None
    history: list[RelationshipChange]

class SubjectiveState:
    familiarity: float | None     # 0..1
    affinity: float | None        # -1..1
    trust: float | None           # 0..1
    comfort: float | None         # 0..1

class PartyConfirmation:
    party_id: str
    evidence_id: str
    intent: Literal["affirm", "decline"]
    recorded_at: datetime

class RelationshipAssessment:
    type_id: str
    status: Literal["candidate", "active", "dormant", "ended"]
    basis: str                    # e.g. behavioral_inference / mutual_explicit_confirmation
    confidence: float | None
    evidence_ids: list[str]
    confirmations: list[PartyConfirmation]  # required by policies needing mutual explicit confirmation
    assessed_at: datetime

class AttitudeEstimate:
    estimate: str
    confidence: float | None
    evidence_ids: list[str]
    assessed_at: datetime

class RelationshipChange:
    changed_at: datetime
    changes: dict
    evidence_ids: list[str]
    source: str
```

Lifecycle belongs to each relationship-type assessment, not to the entire person record. The `RelationshipRecord` remains as the durable link to that subject and its history even when one or all relationship types end. This lets one type become dormant or end without incorrectly changing other types.

This conceptual schema deliberately separates Ani's subjective relationship from social relationship assessments and from estimates of the other party's attitude.

## 12. Runtime integration and model independence

The first implementation is a normal Python domain module called directly by Ani Runtime.

Recommended flow:

```text
Conversation / interaction events
            |
            v
       Ani Runtime
            |
            v
   Model observes interaction
            |
            v
 Structured relationship proposal
            |
            v
 Relationship Domain
   - validate
   - resolve evidence
   - apply formation policy
   - commit snapshot + change history
            |
            v
       Persistence
```

Important constraints:

- Rocinante does not need to invoke MCP tools or perform function calling for Relationship to work.
- The model can produce a structured proposal; Ani Runtime parses/validates it and calls the Python API.
- The model never writes directly to the database.
- If the model output is malformed or unsupported, reject the proposal and leave state unchanged.
- Test Rocinante's actual structured-output reliability before choosing a final serialization strategy. Do not assume that a model's advertised tool capability guarantees reliable tool calls.
- MCP is a possible future adapter around the same domain API, not a dependency of this prototype.
- Do not introduce Hermes, OpenClaw, a second Agent Runtime, or an independent Thinking Model as part of this work.

## 13. Persona boundary

Persona describes Ani's enduring personality and expression tendencies. It must not hard-code the user's relationship identity.

Remove the assumption that the user is automatically Ani's girlfriend/boyfriend/partner. Relationship status comes from Relationship Domain and can develop through interaction.

Personality traits such as emotional expressiveness, warmth, a tendency toward jealousy, or possessive expression can remain personality-level tendencies if desired. Their expression should be contextual and must not force a relationship type, presume reciprocity, or override the other party's autonomy.

In short:

- Persona: how Ani tends to feel and express herself.
- Relationship: whom she knows, how she feels about them, and what kind of relationship has actually formed.
- Memory: what happened between them and why the relationship changed.

## 14. Explicit non-goals for this prototype

Do not implement these as part of Relationship Prototype:

- MCP server or MCP-only architecture;
- autonomous message initiation or social scheduling;
- QQ / NoneBot / Kirara / OpenClaw gateway integration;
- an independent Thinking Model;
- a general-purpose social graph or group relationship system;
- automatic decay of affection/trust based only on time;
- hard-coded message-count thresholds for friendship;
- a universal relationship-confirmation rule;
- LLM direct database access;
- full conversation duplication inside Relationship storage.

These may be future integrations or separate domains, but they are not prerequisites for the current prototype.

## 15. Prototype acceptance criteria

The prototype is ready for integration when it can demonstrate the following:

1. A user is not initialized as Ani's romantic partner by default.
2. A relationship record is created only after meaningful direct interaction.
3. Human and agent subjects can be represented using the same subject model.
4. Multiple relationship types can coexist for one target.
5. Unknown values remain `null`; known neutral values remain numeric zero.
6. Affinity supports negative and positive values; the other three dimensions use non-negative ranges.
7. Ani's subjective state is not confused with the target's attitude toward Ani.
8. Friendship can be established from contextual behavioral evidence without a verbal confirmation ceremony.
9. Romantic-partner and spouse types cannot be established without explicit mutual confirmation.
10. Relationship updates are partial, evidence-linked proposals validated by Python.
11. Memory stores events; Relationship references them and maintains a compact state-change history.
12. Conflicting evidence can revise an estimate without erasing historical evidence.
13. Inactivity may make a relationship dormant, but does not by itself end it or decay emotional dimensions.
14. Malformed model output cannot corrupt persisted relationship state.
15. The domain can be used without MCP, Hermes, OpenClaw, or reliable model-side tool calling.

## 16. Decisions intentionally left configurable

These are implementation configuration choices, not reasons to reopen the design interview:

- exact inactivity threshold for `dormant`;
- initial registry contents beyond the clearly defined examples;
- persistence backend and table layout;
- exact confidence calibration and minimum evidence policy;
- concrete JSON Schema / Pydantic proposal format;
- pruning/retention policy for old change-history entries.

Defaults should be conservative. When evidence or confidence is insufficient, retain `unknown` / `candidate` rather than forcing a classification.

---

**Design principle:** Relationship is a compact, explainable model of lived social experience. It should help Ani remember how a relationship formed and how she currently understands it, without pretending that people can be reduced to scores or that inferred feelings are facts.
