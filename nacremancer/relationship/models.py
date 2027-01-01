"""Typed records for the relationship domain.

Pure data, no I/O (RELATIONSHIP.md §7, §9, §11). Timestamps are ISO-8601
UTC strings, matching the archive style in ``nacremancer/memory/models.py``.
Vocabulary is exposed as plain tuples; later slices add validation and
behaviour without changing these shapes.
"""

from dataclasses import dataclass, field

# Subject kinds (§7), assessment lifecycle (§6), confirmation intent and
# other-attitude vocabulary (§4, §11).
SUBJECT_KINDS = ("human", "agent")
ASSESSMENT_STATUSES = ("candidate", "active", "dormant", "ended")
CONFIRMATION_INTENTS = ("affirm", "decline")
ATTITUDE_ESTIMATES = ("unknown", "positive", "neutral", "negative", "uncertain")

__all__ = [
    "ASSESSMENT_STATUSES",
    "ATTITUDE_ESTIMATES",
    "CONFIRMATION_INTENTS",
    "SUBJECT_KINDS",
    "AttitudeEstimate",
    "ChannelIdentity",
    "PartyConfirmation",
    "RelationshipAssessment",
    "RelationshipChange",
    "RelationshipRecord",
    "Subject",
    "SubjectiveState",
]


@dataclass(frozen=True)
class ChannelIdentity:
    """A platform-specific identifier for a subject (§7)."""

    platform: str
    external_id: str


@dataclass(frozen=True)
class Subject:
    """A person or agent, with channel aliases kept off the stable id (§7)."""

    id: str
    kind: str
    aliases: list[ChannelIdentity] = field(default_factory=list)


@dataclass(frozen=True)
class SubjectiveState:
    """the persona's own dimensions; ``None`` means unknown, not neutral (§3.1)."""

    familiarity: float | None = None  # 0..1
    affinity: float | None = None  # -1..1
    trust: float | None = None  # 0..1
    comfort: float | None = None  # 0..1


@dataclass(frozen=True)
class PartyConfirmation:
    """One party's explicit affirmation or decline, tied to evidence (§5.1)."""

    party_id: str
    evidence_id: str
    intent: str  # CONFIRMATION_INTENTS
    recorded_at: str


@dataclass(frozen=True)
class RelationshipAssessment:
    """A per-type social assessment; types coexist independently (§5, §6)."""

    type_id: str
    status: str  # ASSESSMENT_STATUSES
    basis: str
    confidence: float | None = None
    evidence_ids: tuple[str, ...] | list[str] = ()
    confirmations: tuple[PartyConfirmation, ...] | list[PartyConfirmation] = ()
    assessed_at: str | None = None


@dataclass(frozen=True)
class AttitudeEstimate:
    """the persona's fallible estimate of how the target regards the persona (§4)."""

    estimate: str  # ATTITUDE_ESTIMATES
    confidence: float | None = None
    evidence_ids: tuple[str, ...] | list[str] = ()
    assessed_at: str | None = None


@dataclass(frozen=True)
class RelationshipChange:
    """One append-only history row for a meaningful state change (§9)."""

    changed_at: str
    changes: dict
    evidence_ids: tuple[str, ...] | list[str]
    source: str
    reason: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class RelationshipRecord:
    """The durable link from the persona to one target subject (§11)."""

    id: str
    owner_id: str
    target_subject_id: str
    created_at: str
    subjective_state: SubjectiveState = field(default_factory=SubjectiveState)
    assessments: list[RelationshipAssessment] = field(default_factory=list)
    other_attitude_estimate: AttitudeEstimate | None = None
    history: list[RelationshipChange] = field(default_factory=list)
