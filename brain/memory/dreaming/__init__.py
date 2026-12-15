"""Dreaming Runtime v0.1: snapshot, consolidation, exploration, scheduling."""

from brain.memory.dreaming.consolidation import (
    AUTO_COMMIT_MIN_CONFIDENCE,
    MEMORY_CHANGE_OPERATIONS,
    DreamingProposalError,
    build_consolidation_prompt,
    parse_consolidation_proposal,
    parse_consolidation_result,
    parse_core_memory_proposals,
)
from brain.memory.dreaming.exploration import (
    build_exploration_prompt,
    filter_repeated_invalid_hypotheses,
    parse_exploration_proposal,
)
from brain.memory.dreaming.forgetting import (
    DEFAULT_DECAY_HALF_LIFE_DAYS,
    DEFAULT_DORMANT_THRESHOLD,
    ForgettingPolicy,
    ForgettingReport,
    apply_forgetting_in_txn,
    decay_factor,
    format_forgetting_report,
    memory_retention_score,
)
from brain.memory.dreaming.models import (
    CORE_MEMORY_KINDS,
    Association,
    CoreMemoryProposal,
    DreamingResult,
    DreamRequest,
    EvidenceProfile,
    ExperienceEvent,
    ExplorationProposal,
    Hypothesis,
    KnowledgeCandidate,
    MemoryChangeProposal,
    MemoryVersion,
    OpenQuestion,
    RelationshipUpdateProposal,
    VerificationOutcome,
    VerificationRound,
)
from brain.memory.dreaming.queue import (
    DEFAULT_EVENT_THRESHOLD_COUNT,
    DEFAULT_EVENT_THRESHOLD_VALUE,
    DEFAULT_HIGH_PRIORITY_IMPORTANCE,
    ExperienceQueue,
)
from brain.memory.dreaming.relationship_proposal import (
    DREAMING_PROPOSAL_SOURCE,
    build_relationship_proposal_prompt,
    parse_relationship_update_proposals,
)
from brain.memory.dreaming.run import (
    DEFAULT_EXPLORATION_TEMPERATURE,
    Dreaming,
    DreamingError,
)
from brain.memory.dreaming.scheduler import (
    DEFAULT_IDLE_DURATION,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_SCHEDULED_FALLBACK_INTERVAL,
    SCHEDULED_FALLBACK_REASON,
    DreamingScheduler,
    DreamingWorker,
    ForegroundActivity,
)
from brain.memory.dreaming.selection import (
    DEFAULT_MEMORY_SELECTION_LIMIT,
    DEFAULT_MEMORY_SELECTION_MAX_TOKENS,
    DEFAULT_ROTATION_DAYS,
    score_memory,
    select_memories,
)
from brain.memory.dreaming.store import (
    CoreMemoryProtectedError,
    DreamingStore,
    MemoryDeletionNotAllowed,
    RollbackConflictError,
    StaleRunError,
)
from brain.memory.dreaming.verification import (
    DEFAULT_REFLECTION_MAX_CALLS,
    DEFAULT_REFLECTION_MAX_COMPLETION_TOKENS,
    DEFAULT_REFLECTION_MAX_PROMPT_TOKENS,
    DEFAULT_REFLECTION_MAX_ROUNDS,
    DEFAULT_REFLECTION_MAX_SECONDS,
    DEFAULT_REFLECTION_MIN_ROUNDS,
    ReflectionBudget,
    build_evidence_profile,
    build_verification_prompt,
    compute_confidence,
    parse_verification_decision,
    retrieve_evidence,
    verify_hypotheses,
)

__all__ = [
    "AUTO_COMMIT_MIN_CONFIDENCE",
    "CORE_MEMORY_KINDS",
    "DEFAULT_DECAY_HALF_LIFE_DAYS",
    "DEFAULT_DORMANT_THRESHOLD",
    "DEFAULT_REFLECTION_MAX_CALLS",
    "DEFAULT_REFLECTION_MAX_COMPLETION_TOKENS",
    "DEFAULT_REFLECTION_MAX_PROMPT_TOKENS",
    "DEFAULT_REFLECTION_MAX_ROUNDS",
    "DEFAULT_REFLECTION_MAX_SECONDS",
    "DEFAULT_REFLECTION_MIN_ROUNDS",
    "DEFAULT_EVENT_THRESHOLD_COUNT",
    "DEFAULT_EVENT_THRESHOLD_VALUE",
    "DEFAULT_HIGH_PRIORITY_IMPORTANCE",
    "DEFAULT_EXPLORATION_TEMPERATURE",
    "DEFAULT_IDLE_DURATION",
    "DEFAULT_MEMORY_SELECTION_LIMIT",
    "DEFAULT_MEMORY_SELECTION_MAX_TOKENS",
    "DEFAULT_POLL_INTERVAL",
    "DEFAULT_ROTATION_DAYS",
    "DEFAULT_SCHEDULED_FALLBACK_INTERVAL",
    "SCHEDULED_FALLBACK_REASON",
    "Association",
    "CoreMemoryProposal",
    "CoreMemoryProtectedError",
    "DreamRequest",
    "EvaluationCheck",
    "Dreaming",
    "DreamingError",
    "DreamingProposalError",
    "DreamingResult",
    "DreamingScheduler",
    "DreamingStore",
    "DreamingWorker",
    "ExperienceEvent",
    "ExperienceQueue",
    "EvidenceProfile",
    "ExplorationProposal",
    "FakeLongitudinalChat",
    "ForegroundActivity",
    "ForgettingPolicy",
    "ForgettingReport",
    "Hypothesis",
    "KnowledgeCandidate",
    "LongitudinalReport",
    "MEMORY_CHANGE_OPERATIONS",
    "MemoryChangeProposal",
    "MemoryDeletionNotAllowed",
    "MemoryVersion",
    "OpenQuestion",
    "ReflectionBudget",
    "RelationshipUpdateProposal",
    "RollbackConflictError",
    "StaleRunError",
    "VerificationOutcome",
    "VerificationRound",
    "build_consolidation_prompt",
    "DREAMING_PROPOSAL_SOURCE",
    "build_evidence_profile",
    "build_exploration_prompt",
    "apply_forgetting_in_txn",
    "build_relationship_proposal_prompt",
    "build_verification_prompt",
    "compute_confidence",
    "decay_factor",
    "filter_repeated_invalid_hypotheses",
    "format_forgetting_report",
    "memory_retention_score",
    "parse_consolidation_proposal",
    "parse_consolidation_result",
    "parse_core_memory_proposals",
    "parse_exploration_proposal",
    "parse_relationship_update_proposals",
    "parse_verification_decision",
    "retrieve_evidence",
    "run_longitudinal_evaluation",
    "score_memory",
    "select_memories",
    "verify_hypotheses",
]


_EVALUATION_EXPORTS = {
    "EvaluationCheck",
    "FakeLongitudinalChat",
    "LongitudinalReport",
    "run_longitudinal_evaluation",
}


def __getattr__(name: str):
    """Lazy-load evaluation names so ``python -m ...evaluation`` is clean."""
    if name in _EVALUATION_EXPORTS:
        from brain.memory.dreaming import evaluation

        return getattr(evaluation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
