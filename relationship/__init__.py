"""Public entry point for the relationship domain (RELATIONSHIP.md §7–§11).

``Relationship`` is the shipped surface: subjects and channel aliases,
explicit record creation, current record loading, and append-only change
history. It stores an injectable ``clock`` and ``evidence_exists`` callable so
later slices can validate evidence without importing ``brain.memory``.

The caller owns the runtime boundary: records are never created implicitly
for every subject encountered (§8.1).
"""

import uuid
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from relationship.lifecycle import (
    DEFAULT_DORMANT_AFTER_SECONDS,
    SESSION_BOUNDARY_SOURCE,
    DormancyConfig,
    boundary_changes,
    dormancy_candidates,
    last_meaningful_activity,
    wake_candidates,
)
from relationship.models import (
    ASSESSMENT_STATUSES,
    ATTITUDE_ESTIMATES,
    CONFIRMATION_INTENTS,
    SUBJECT_KINDS,
    AttitudeEstimate,
    ChannelIdentity,
    PartyConfirmation,
    RelationshipAssessment,
    RelationshipChange,
    RelationshipRecord,
    Subject,
    SubjectiveState,
)
from relationship.proposal import (
    PROPOSAL_FIELDS,
    ProposalRejected,
    ProposalResult,
    RelationshipProposal,
    build_change,
    commit_proposal,
    normalize_proposal,
    validate_proposal,
)
from relationship.store import Store
from relationship.profile_store import ProfileStore

__all__ = [
    "ASSESSMENT_STATUSES",
    "ATTITUDE_ESTIMATES",
    "CONFIRMATION_INTENTS",
    "DEFAULT_DB_PATH",
    "DEFAULT_DORMANT_AFTER_SECONDS",
    "PROPOSAL_FIELDS",
    "SESSION_BOUNDARY_SOURCE",
    "SUBJECT_KINDS",
    "AttitudeEstimate",
    "ChannelIdentity",
    "DormancyConfig",
    "PartyConfirmation",
    "ProposalRejected",
    "ProposalResult",
    "Relationship",
    "RelationshipAssessment",
    "RelationshipChange",
    "RelationshipProposal",
    "RelationshipRecord",
    "Subject",
    "SubjectiveState",
    "boundary_changes",
    "build_change",
    "default_db_path",
    "default_persons_dir",
    "commit_proposal",
    "dormancy_candidates",
    "last_meaningful_activity",
    "normalize_proposal",
    "validate_proposal",
    "wake_candidates",
]

# Legacy path kept only for callers that still import the constant. The active
# store is resolved per persona via :func:`default_db_path`.
DEFAULT_DB_PATH = Path("data") / "relationship" / "ani_relationship.sqlite3"


def default_db_path() -> Path:
    """The legacy relationship database path (kept for migration/scripts)."""
    from persona import current_persona

    return current_persona().relationship_db_path


def default_persons_dir() -> Path:
    """The active persona's Person Profile directory."""
    from persona import current_persona

    return current_persona().persons_dir


class Relationship:
    """Relationship records backed by a local SQLite file."""

    def __init__(
        self,
        path=None,
        *,
        clock=datetime.now,
        evidence_exists: Callable[[str], bool] | None = None,
        dormant_after_seconds: float | None = None,
        read_only: bool = False,
    ) -> None:
        if path is None:
            self._store = ProfileStore(default_persons_dir(), read_only=read_only)
        else:
            self._store = Store(path, read_only=read_only)
        self._clock = clock
        self._evidence_exists = evidence_exists
        self._dormancy_config = DormancyConfig(
            DEFAULT_DORMANT_AFTER_SECONDS
            if dormant_after_seconds is None
            else dormant_after_seconds
        )

    def _now(self) -> str:
        return self._clock().astimezone(UTC).isoformat()

    @property
    def dormancy_config(self) -> DormancyConfig:
        """The dormancy threshold used by :meth:`on_session_boundary`."""
        return self._dormancy_config

    @property
    def evidence_exists(self) -> Callable[[str], bool] | None:
        """Callable used by later slices to resolve Memory event ids."""
        return self._evidence_exists

    # -- subjects (§7) -----------------------------------------------------

    def upsert_subject(self, subject: Subject) -> None:
        """Write a subject and replace its alias set (never merges by name)."""
        if subject.kind not in SUBJECT_KINDS:
            raise ValueError(
                f"invalid subject kind {subject.kind!r}; "
                f"expected one of {SUBJECT_KINDS}"
            )
        for alias in subject.aliases:
            if not alias.platform or not alias.external_id:
                raise ValueError("channel alias needs a platform and external_id")
        self._store.upsert_subject(subject)

    def get_subject(self, subject_id: str) -> Subject | None:
        return self._store.get_subject(subject_id)

    def find_subject_by_alias(self, platform: str, external_id: str) -> Subject | None:
        """Resolve an exact ``(platform, external_id)`` alias, never a name."""
        return self._store.find_subject_by_alias(platform, external_id)

    def add_alias(self, subject_id: str, alias: ChannelIdentity) -> None:
        """Attach one explicit channel alias to an existing subject."""
        if not alias.platform or not alias.external_id:
            raise ValueError("channel alias needs a platform and external_id")
        self._store.add_alias(subject_id, alias)

    # -- records (§8.1, §11) ----------------------------------------------

    def create_record(
        self, owner_id: str, target_subject_id: str
    ) -> RelationshipRecord:
        """Create the durable persona -> target record.

        This is an explicit caller action, not an automatic side effect of
        observing a subject. Callers create a record only after a meaningful
        direct interaction that provides relational evidence (§8.1); merely
        hearing a name, seeing a mention, or importing a contact is not
        enough. There is deliberately no message-count threshold.

        Both subjects must already exist. The record starts with all
        subjective dimensions unknown, no assessments, and no relationship
        type: the persona's owner id does not imply any relationship type. Calling
        again for the same ``(owner_id, target_subject_id)`` returns the
        existing record.
        """
        self._require_subject(owner_id, "owner")
        self._require_subject(target_subject_id, "target")
        existing = self._store.get_record(target_subject_id, owner_id)
        if existing is not None:
            return existing

        record = RelationshipRecord(
            id=uuid.uuid4().hex,
            owner_id=owner_id,
            target_subject_id=target_subject_id,
            created_at=self._now(),
            subjective_state=SubjectiveState(),
            assessments=[],
            other_attitude_estimate=None,
            history=[],
        )
        self._store.insert_record(record)
        return self._store.get_record(target_subject_id, owner_id) or record

    def get_record(
        self, target_subject_id: str, owner_id: str | None = None
    ) -> RelationshipRecord | None:
        """Load the record for a target, optionally scoped to one owner.

        With no ``owner_id``, the target must have exactly one record; an
        ambiguous target raises ``ValueError`` instead of guessing.
        """
        return self._store.get_record(target_subject_id, owner_id)

    def list_records(self, owner_id: str | None = None) -> list[RelationshipRecord]:
        """All records, optionally for one owner."""
        return self._store.list_records(owner_id)

    # -- proposals (§8.3–§10) ---------------------------------------------

    def apply_proposal(
        self,
        target_subject_id: str,
        proposal,
        *,
        owner_id: str | None = None,
    ) -> ProposalResult:
        """Validate and atomically apply a partial relationship proposal.

        A proposal never creates a subject or record: the record must already
        exist (§8.1). Rejection raises one :class:`ProposalRejected` carrying
        every reason and leaves all persisted state untouched.
        """
        try:
            record = self._store.get_record(target_subject_id, owner_id)
        except ValueError as exc:
            raise ProposalRejected(str(exc)) from exc
        if record is None:
            raise ProposalRejected(
                f"no relationship record for target {target_subject_id!r}"
            )

        normalized = normalize_proposal(proposal)
        plan, reasons = validate_proposal(
            record,
            normalized,
            evidence_exists=self._evidence_exists,
            clock=self._clock,
            subject_exists=self._subject_ok,
        )
        if reasons:
            raise ProposalRejected(reasons)

        return commit_proposal(self._store, record, plan, self._now())

    # -- session-boundary cadence (§8.2) ----------------------------------

    def on_session_boundary(
        self,
        target_subject_ids: str | Iterable[str],
        *,
        owner_id: str | None = None,
        now: datetime | None = None,
        interacted: bool = True,
        dormant_after_seconds: float | None = None,
    ) -> list[ProposalResult]:
        """Apply one dormancy/wake review at a session boundary (§8.2).

        This is the only cadence hook: there is deliberately no per-message
        update path. Call it once before or after a session with the subjects
        that took part. For each existing record it either wakes dormant types
        (``interacted=True``, the default) or puts stale active types to sleep
        (``interacted=False``). Subjective dimensions are never touched.

        Records are never created here (§8.1); unknown targets are skipped and
        absent from the result. A change writes exactly one compact history
        row per record with source ``session_boundary``. A repeat call for the
        same state is a no-op and adds no history. ``dormant_after_seconds``
        overrides the constructor threshold for this call only.
        """
        if isinstance(target_subject_ids, str):
            targets = (target_subject_ids,)
        else:
            targets = tuple(target_subject_ids)

        moment = self._boundary_time(now)
        stamp = moment.isoformat()
        config = (
            self._dormancy_config
            if dormant_after_seconds is None
            else DormancyConfig(dormant_after_seconds)
        )

        results: list[ProposalResult] = []
        for target in targets:
            record = self._store.get_record(target, owner_id)
            if record is None:
                continue

            changes = boundary_changes(
                record, now=moment, config=config, interacted=interacted
            )
            if not changes:
                results.append(
                    ProposalResult(
                        changed_fields=(), changes={}, history_recorded=False
                    )
                )
                continue

            fragments = {new.type_id: fragment for _, new, fragment in changes}
            changed_fields = tuple(dict.fromkeys(new.type_id for _, new, _ in changes))
            history = RelationshipChange(
                changed_at=stamp,
                changes=fragments,
                evidence_ids=(),
                source=SESSION_BOUNDARY_SOURCE,
                reason=(
                    "session boundary: resumed meaningful interaction"
                    if interacted
                    else "session boundary: no meaningful interaction within threshold"
                ),
            )

            with self._store.transaction():
                for _, new, _ in changes:
                    self._store.upsert_assessment(record.id, new)
                self._store.append_change(record.id, history)

            results.append(
                ProposalResult(
                    changed_fields=changed_fields,
                    changes=fragments,
                    history_recorded=True,
                )
            )
        return results

    # -- state, assessments, attitude -------------------------------------

    def save_subjective_state(self, record_id: str, state: SubjectiveState) -> None:
        """Replace the current subjective dimensions for a record."""
        self._store.save_subjective_state(record_id, state, self._now())

    def upsert_assessment(
        self, record_id: str, assessment: RelationshipAssessment
    ) -> None:
        """Write the current snapshot for one relationship type."""
        if assessment.status not in ASSESSMENT_STATUSES:
            raise ValueError(
                f"invalid assessment status {assessment.status!r}; "
                f"expected one of {ASSESSMENT_STATUSES}"
            )
        for confirmation in assessment.confirmations:
            if confirmation.intent not in CONFIRMATION_INTENTS:
                raise ValueError(
                    f"invalid confirmation intent {confirmation.intent!r}; "
                    f"expected one of {CONFIRMATION_INTENTS}"
                )
        self._store.upsert_assessment(record_id, assessment)

    def save_attitude(self, record_id: str, estimate: AttitudeEstimate) -> None:
        """Replace the persona's estimate of how the target regards the persona."""
        if estimate.estimate not in ATTITUDE_ESTIMATES:
            raise ValueError(
                f"invalid attitude estimate {estimate.estimate!r}; "
                f"expected one of {ATTITUDE_ESTIMATES}"
            )
        self._store.save_attitude(record_id, estimate)

    # -- history (§9) ------------------------------------------------------

    def record_change(self, record_id: str, change: RelationshipChange) -> None:
        """Append one meaningful change to the record's history."""
        if self._store.get_record_by_id(record_id) is None:
            raise ValueError(f"unknown relationship record {record_id!r}")
        self._store.append_change(record_id, change)

    def get_history(self, record_id: str) -> list[RelationshipChange]:
        """History in append order; older rows are never rewritten."""
        return self._store.get_changes(record_id)

    # -- maintenance -------------------------------------------------------

    def export(self) -> dict:
        return self._store.export_dict()

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- helpers -----------------------------------------------------------

    def _require_subject(self, subject_id: str, role: str) -> Subject:
        subject = self._store.get_subject(subject_id)
        if subject is None:
            raise ValueError(f"{role} subject {subject_id!r} does not exist")
        return subject

    def _subject_ok(self, subject_id: str) -> bool:
        subject = self._store.get_subject(subject_id)
        return subject is not None and subject.kind in SUBJECT_KINDS

    def _boundary_time(self, now: datetime | None) -> datetime:
        moment = self._clock() if now is None else now
        if not isinstance(moment, datetime):
            raise TypeError("now must be a datetime")
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        return moment.astimezone(UTC)
