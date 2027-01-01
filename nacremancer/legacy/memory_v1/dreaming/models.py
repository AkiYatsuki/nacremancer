"""Plain records for the dreaming subsystem.

Kept free of I/O so they can be built, compared and asserted in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExperienceEvent:
    """One wake-time experience queued for a future Dreaming run."""

    seq: int
    id: str
    timestamp: str
    content: str
    importance: float
    source_id: str
    processing_status: str = "pending"
    topic: str | None = None
    keywords: tuple[str, ...] = ()
    with_whom: str | None = None
    speaker: str | None = None
    experiencer: str | None = None
    actor: str | None = None
    subject: str | None = None

    def as_dict(self) -> dict:
        return {
            "seq": self.seq,
            "id": self.id,
            "timestamp": self.timestamp,
            "content": self.content,
            "importance": self.importance,
            "source_id": self.source_id,
            "processing_status": self.processing_status,
            "topic": self.topic,
            "keywords": list(self.keywords),
            "with_whom": self.with_whom,
            "speaker": self.speaker,
            "experiencer": self.experiencer,
            "actor": self.actor,
            "subject": self.subject,
        }


@dataclass(frozen=True)
class DreamRequest:
    """A pending request for a future Dreaming run (never starts one itself)."""

    id: str
    created_at: str
    status: str
    reason: str
    event_count: int
    total_value: float
    trigger_checkpoint: int


@dataclass(frozen=True)
class KnowledgeCandidate:
    """A validated Knowledge item proposed by the consolidation model."""

    content: str
    evidence_event_ids: tuple[str, ...]
    confidence: float = 0.7
    topic: str | None = None
    keywords: tuple[str, ...] = ()
    with_whom: str | None = None
    subject: str | None = None


@dataclass(frozen=True)
class Association:
    """A proposed link between two existing memories.

    Never a fact: associations stay in their own table and are never written
    into ``memory_entries`` as Knowledge.
    """

    description: str
    source_memory_id: str
    target_memory_id: str
    confidence: float = 0.5
    memory_ids: tuple[str, ...] = ()
    evidence_event_ids: tuple[str, ...] = ()
    topic: str | None = None
    status: str = "proposed"
    id: str = ""
    dreaming_run_id: str | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class Hypothesis:
    """A speculative explanation with explicit supporting/counter evidence."""

    statement: str
    confidence: float = 0.5
    supporting_evidence_ids: tuple[str, ...] = ()
    contradicting_evidence_ids: tuple[str, ...] = ()
    related_memory_ids: tuple[str, ...] = ()
    topic: str | None = None
    status: str = "proposed"
    id: str = ""
    dreaming_run_id: str | None = None
    created_at: str | None = None
    last_reviewed_at: str | None = None
    subject: str | None = None


@dataclass(frozen=True)
class OpenQuestion:
    """A question the run could not settle; kept for future verification."""

    question: str
    related_memory_ids: tuple[str, ...] = ()
    related_evidence_ids: tuple[str, ...] = ()
    current_hypothesis: str | None = None
    topic: str | None = None
    status: str = "open"
    id: str = ""
    dreaming_run_id: str | None = None
    created_at: str | None = None
    reactivated_by_run_id: str | None = None
    reactivated_at: str | None = None


@dataclass(frozen=True)
class ExplorationProposal:
    """Validated exploration output for one run (may be entirely empty)."""

    associations: tuple[Association, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    open_questions: tuple[OpenQuestion, ...] = ()


@dataclass(frozen=True)
class EvidenceProfile:
    """Summary of evidence diversity used when evaluating confidence."""

    source_count: int = 0
    independent_sources: tuple[str, ...] = ()
    distinct_dates: tuple[str, ...] = ()
    temporal_repetition: bool = False
    counter_evidence_count: int = 0
    has_counter_evidence: bool = False
    supporting_event_count: int = 0
    related_memory_count: int = 0
    prediction_validated: bool = False

    def as_dict(self) -> dict:
        return {
            "source_count": self.source_count,
            "independent_sources": list(self.independent_sources),
            "distinct_dates": list(self.distinct_dates),
            "temporal_repetition": self.temporal_repetition,
            "counter_evidence_count": self.counter_evidence_count,
            "has_counter_evidence": self.has_counter_evidence,
            "supporting_event_count": self.supporting_event_count,
            "related_memory_count": self.related_memory_count,
            "prediction_validated": self.prediction_validated,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "EvidenceProfile":
        data = data or {}
        return cls(
            source_count=int(data.get("source_count", 0)),
            independent_sources=tuple(data.get("independent_sources", ())),
            distinct_dates=tuple(data.get("distinct_dates", ())),
            temporal_repetition=bool(data.get("temporal_repetition", False)),
            counter_evidence_count=int(data.get("counter_evidence_count", 0)),
            has_counter_evidence=bool(data.get("has_counter_evidence", False)),
            supporting_event_count=int(data.get("supporting_event_count", 0)),
            related_memory_count=int(data.get("related_memory_count", 0)),
            prediction_validated=bool(data.get("prediction_validated", False)),
        )


@dataclass(frozen=True)
class VerificationRound:
    """One reflection round on one hypothesis (persisted for auditability)."""

    hypothesis_id: str
    round_index: int
    decision: str
    statement: str
    confidence: float
    supporting_evidence_ids: tuple[str, ...] = ()
    contradicting_evidence_ids: tuple[str, ...] = ()
    related_memory_ids: tuple[str, ...] = ()
    retrieved_memory_ids: tuple[str, ...] = ()
    retrieved_event_ids: tuple[str, ...] = ()
    question: str | None = None
    rationale: str | None = None
    continue_reflection: bool = False
    evidence_profile: EvidenceProfile = field(default_factory=EvidenceProfile)
    id: str = ""
    dreaming_run_id: str | None = None
    created_at: str | None = None
    subject: str | None = None


@dataclass(frozen=True)
class VerificationOutcome:
    """Final verification state for one run (persisted in the same commit)."""

    rounds: tuple[VerificationRound, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    open_questions: tuple[OpenQuestion, ...] = ()
    budget_exhausted: bool = False
    stopped_reason: str | None = None

    @property
    def round_ids(self) -> tuple[str, ...]:
        return tuple(round_.id for round_ in self.rounds if round_.id)


CORE_MEMORY_KINDS = ("user_pinned", "ani_proposed", "system_protected")
CORE_MEMORY_KIND_LABELS = {
    "user_pinned": "user-pinned",
    "ani_proposed": "Ani-proposed",
    "system_protected": "system-protected",
}


@dataclass(frozen=True)
class CoreMemoryProposal:
    """An Ani-proposed promotion of an existing memory to Core Memory."""

    memory_id: str
    reason: str
    evidence_ids: tuple[str, ...] = ()
    dreaming_run_id: str | None = None
    status: str = "pending"
    id: str = ""
    created_at: str | None = None
    decided_at: str | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "memory_id": self.memory_id,
            "dreaming_run_id": self.dreaming_run_id,
            "reason": self.reason,
            "evidence_ids": list(self.evidence_ids),
            "status": self.status,
            "created_at": self.created_at,
            "decided_at": self.decided_at,
        }


@dataclass(frozen=True)
class MemoryVersion:
    """One immutable memory history row (including rollbacks)."""

    memory_id: str
    version: int
    previous_content: str | None
    new_content: str
    change_reason: str | None
    evidence_ids: tuple[str, ...] = ()
    dreaming_run_id: str | None = None
    id: str = ""
    created_at: str | None = None


@dataclass(frozen=True)
class MemoryChangeProposal:
    """A proposed merge/compress/reinterpret/revise of existing memories.

    Low-risk changes (high confidence, not disputed) may be committed during
    the run; everything else is staged for explicit accept/reject review.
    ``evidence_ids`` are snapshot references (experience event ids or existing
    memory ids), never raw DB row ids.
    """

    operation: str
    target_memory_ids: tuple[str, ...]
    proposed_content: str
    change_reason: str
    evidence_ids: tuple[str, ...]
    confidence: float = 0.7
    disputed: bool = False
    previous_versions: tuple[tuple[str, str], ...] = ()
    id: str = ""
    dreaming_run_id: str | None = None
    status: str = "pending"
    created_at: str | None = None
    decided_at: str | None = None


@dataclass(frozen=True)
class RelationshipUpdateProposal:
    """A neutral Dreaming proposal for the independent Relationship Runtime.

    Pure data: this module never imports ``relationship`` or writes its store.
    ``to_relationship_proposal`` produces the exact contract shape accepted by
    ``Relationship.apply_proposal``; ``source`` is controlled by the runtime,
    never taken from the model.
    """

    target_subject_id: str
    observations: tuple[str, ...] = ()
    change_reasons: tuple[str, ...] = ()
    revisions: tuple[str, ...] = ()
    dimension_updates: dict = field(default_factory=dict)
    relationship_assessments: list = field(default_factory=list)
    other_attitude_estimate: dict | None = None
    evidence_ids: tuple[str, ...] = ()
    reason: str | None = None
    owner_id: str | None = None
    source: str = "model_proposal"
    id: str = ""
    dreaming_run_id: str | None = None
    status: str = "pending"
    created_at: str | None = None
    decided_at: str | None = None
    decision_reason: str | None = None

    def to_relationship_proposal(self) -> dict:
        """Return the six-field contract expected by Relationship Runtime."""
        return {
            "dimension_updates": dict(self.dimension_updates),
            "relationship_assessments": list(self.relationship_assessments),
            "other_attitude_estimate": (
                None
                if self.other_attitude_estimate is None
                else dict(self.other_attitude_estimate)
            ),
            "evidence_ids": list(self.evidence_ids),
            "reason": self.reason,
            "source": self.source,
        }


@dataclass(frozen=True)
class DreamingResult:
    """Outcome of one run; stable to return again when a run is retried."""

    run_id: str
    status: str
    memory_ids: tuple[str, ...]
    input_checkpoint: int
    output_checkpoint: int | None
    association_ids: tuple[str, ...] = ()
    hypothesis_ids: tuple[str, ...] = ()
    open_question_ids: tuple[str, ...] = ()
    verification_round_ids: tuple[str, ...] = ()
    memory_change_ids: tuple[str, ...] = ()
    staged_change_ids: tuple[str, ...] = ()
    relationship_proposal_ids: tuple[str, ...] = ()
    core_proposal_ids: tuple[str, ...] = ()
    dormant_memory_ids: tuple[str, ...] = ()
    reactivated_memory_ids: tuple[str, ...] = ()
    archived_evidence_ids: tuple[str, ...] = ()
    reactivated_question_ids: tuple[str, ...] = ()
