"""Relationship persistence backed by per-person Markdown profiles.

This is a drop-in implementation of the small store surface used by
:class:`relationship.Relationship`.  Each target person has one file under the
active persona's ``persons/`` directory; the record, relationship dimensions,
assessments, attitude estimate, and append-only change history all live in that
profile, so there is no separate relationship database to drift out of sync.

The relationship algorithm is untouched: ``Relationship`` still validates and
commits proposals exactly as before.  Only the storage backend changes.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from nacremancer.person_profile import PersonProfile, PersonProfileStore
from nacremancer.relationship.models import (
    AttitudeEstimate,
    ChannelIdentity,
    PartyConfirmation,
    RelationshipAssessment,
    RelationshipChange,
    RelationshipRecord,
    Subject,
    SubjectiveState,
)

__all__ = ["ProfileStore"]


def _state_to_dict(state: SubjectiveState) -> dict:
    return {
        "familiarity": state.familiarity,
        "affinity": state.affinity,
        "trust": state.trust,
        "comfort": state.comfort,
    }


def _state_from_dict(raw) -> SubjectiveState:
    data = raw if isinstance(raw, dict) else {}
    return SubjectiveState(
        familiarity=data.get("familiarity"),
        affinity=data.get("affinity"),
        trust=data.get("trust"),
        comfort=data.get("comfort"),
    )


def _assessment_to_dict(assessment: RelationshipAssessment) -> dict:
    return {
        "type_id": assessment.type_id,
        "status": assessment.status,
        "basis": assessment.basis,
        "confidence": assessment.confidence,
        "evidence_ids": list(assessment.evidence_ids),
        "confirmations": [
            {
                "party_id": c.party_id,
                "evidence_id": c.evidence_id,
                "intent": c.intent,
                "recorded_at": c.recorded_at,
            }
            for c in assessment.confirmations
        ],
        "assessed_at": assessment.assessed_at,
    }


def _assessment_from_dict(raw: dict) -> RelationshipAssessment:
    return RelationshipAssessment(
        type_id=raw["type_id"],
        status=raw["status"],
        basis=raw.get("basis", ""),
        confidence=raw.get("confidence"),
        evidence_ids=tuple(raw.get("evidence_ids") or ()),
        confirmations=tuple(
            PartyConfirmation(
                party_id=c["party_id"],
                evidence_id=c["evidence_id"],
                intent=c["intent"],
                recorded_at=c["recorded_at"],
            )
            for c in raw.get("confirmations") or ()
        ),
        assessed_at=raw.get("assessed_at"),
    )


def _attitude_to_dict(estimate: AttitudeEstimate | None) -> dict | None:
    if estimate is None:
        return None
    return {
        "estimate": estimate.estimate,
        "confidence": estimate.confidence,
        "evidence_ids": list(estimate.evidence_ids),
        "assessed_at": estimate.assessed_at,
    }


def _attitude_from_dict(raw) -> AttitudeEstimate | None:
    if not isinstance(raw, dict):
        return None
    return AttitudeEstimate(
        estimate=raw["estimate"],
        confidence=raw.get("confidence"),
        evidence_ids=tuple(raw.get("evidence_ids") or ()),
        assessed_at=raw.get("assessed_at"),
    )


def _change_to_dict(change: RelationshipChange) -> dict:
    return {
        "changed_at": change.changed_at,
        "changes": change.changes,
        "evidence_ids": list(change.evidence_ids),
        "source": change.source,
        "reason": change.reason,
        "confidence": change.confidence,
    }


def _change_from_dict(raw: dict) -> RelationshipChange:
    return RelationshipChange(
        changed_at=raw["changed_at"],
        changes=dict(raw.get("changes") or {}),
        evidence_ids=tuple(raw.get("evidence_ids") or ()),
        source=raw.get("source", ""),
        reason=raw.get("reason"),
        confidence=raw.get("confidence"),
    )


class ProfileStore:
    """Store subjects and relationship records inside Person Profiles."""

    def __init__(self, root: str | Path, *, read_only: bool = False) -> None:
        self.root = Path(root)
        self.path = self.root
        self.read_only = read_only
        self._lock = RLock()
        self._profiles = PersonProfileStore(self.root, read_only=read_only)
        self._subjects: dict[str, Subject] = {}
        self._transaction_depth = 0
        self._dirty: set[str] = set()

    # -- transaction -------------------------------------------------------

    @contextmanager
    def transaction(self):
        with self._lock:
            depth = self._transaction_depth
            if depth:
                self._transaction_depth = depth + 1
                try:
                    yield self
                finally:
                    self._transaction_depth = depth
                return
            snapshot_profiles = {
                person_id: copy.deepcopy(profile)
                for person_id, profile in self._profiles._profiles.items()
            }
            snapshot_dirty = set(self._dirty)
            self._transaction_depth = 1
            try:
                yield self
            except BaseException:
                self._profiles._profiles = snapshot_profiles
                self._dirty = snapshot_dirty
                raise
            else:
                dirty = list(self._dirty)
                self._dirty.clear()
                for person_id in dirty:
                    profile = self._profiles._profiles.get(person_id)
                    if profile is not None:
                        self._flush(profile)
            finally:
                self._transaction_depth = 0

    # -- helpers -----------------------------------------------------------

    def _flush(self, profile: PersonProfile) -> None:
        if self.read_only:
            raise PermissionError("relationship profile store is read-only")
        if self._transaction_depth:
            self._dirty.add(profile.person_id)
            return
        self._profiles._flush(profile)

    def _profile_for_record(self, record_id: str) -> PersonProfile | None:
        for profile in self._profiles.list_profiles():
            rel = profile.relationship
            if isinstance(rel, dict) and rel.get("record_id") == record_id:
                return profile
        return None

    def _record_from_profile(self, profile: PersonProfile) -> RelationshipRecord:
        rel = profile.relationship or {}
        return RelationshipRecord(
            id=rel["record_id"],
            owner_id=rel["owner_id"],
            target_subject_id=rel["target_subject_id"],
            created_at=rel.get("created_at", ""),
            subjective_state=_state_from_dict(rel.get("subjective_state")),
            assessments=[
                _assessment_from_dict(item)
                for item in rel.get("assessments") or ()
            ],
            other_attitude_estimate=_attitude_from_dict(
                rel.get("other_attitude_estimate")
            ),
            history=[
                _change_from_dict(item)
                for item in profile.relationship_history
            ],
        )

    def _save_relationship(self, profile: PersonProfile, now: str | None = None) -> None:
        profile.touch(now)
        self._profiles._profiles[profile.person_id] = profile
        self._flush(profile)

    # -- subjects ----------------------------------------------------------

    def _subject_from_profile(self, profile: PersonProfile) -> Subject:
        aliases = [
            ChannelIdentity(
                platform=item.get("platform", ""),
                external_id=item.get("external_id", ""),
            )
            for item in profile.aliases
            if isinstance(item, dict)
        ]
        return Subject(
            id=profile.person_id,
            kind=profile.subject_kind,
            aliases=aliases,
        )

    def upsert_subject(self, subject: Subject) -> None:
        with self._lock:
            for alias in subject.aliases:
                owner = self._alias_owner(alias)
                if owner is not None and owner != subject.id:
                    raise ValueError(
                        f"alias ({alias.platform!r}, {alias.external_id!r}) "
                        f"already belongs to {owner!r}"
                    )
            profile = self._profiles.load(subject.id)
            if profile is not None:
                new_aliases = [
                    {"platform": a.platform, "external_id": a.external_id}
                    for a in subject.aliases
                ]
                changed = (
                    profile.subject_kind != subject.kind
                    or profile.aliases != new_aliases
                )
                if changed:
                    if self.read_only:
                        raise PermissionError(
                            "relationship profile store is read-only"
                        )
                    profile.subject_kind = subject.kind
                    profile.aliases = new_aliases
                    self._save_relationship(profile)
            else:
                self._subjects[subject.id] = subject

    def get_subject(self, subject_id: str) -> Subject | None:
        with self._lock:
            profile = self._profiles.load(subject_id)
            if profile is not None:
                return self._subject_from_profile(profile)
            for candidate in self._profiles.list_profiles():
                if candidate.owner_id == subject_id:
                    return Subject(
                        id=subject_id,
                        kind="agent",
                        aliases=self._subjects.get(
                            subject_id, Subject(subject_id, "agent")
                        ).aliases,
                    )
            return self._subjects.get(subject_id)

    def find_subject_by_alias(
        self, platform: str, external_id: str
    ) -> Subject | None:
        with self._lock:
            for profile in self._profiles.list_profiles():
                for item in profile.aliases:
                    if (
                        isinstance(item, dict)
                        and item.get("platform") == platform
                        and item.get("external_id") == external_id
                    ):
                        return self._subject_from_profile(profile)
            for subject in self._subjects.values():
                for alias in subject.aliases:
                    if alias.platform == platform and alias.external_id == external_id:
                        return subject
            for profile in self._profiles.list_profiles():
                if profile.owner_id is not None:
                    subject = self._subjects.get(profile.owner_id)
                    if subject is not None:
                        for alias in subject.aliases:
                            if (
                                alias.platform == platform
                                and alias.external_id == external_id
                            ):
                                return subject
            return None

    def add_alias(self, subject_id: str, alias: ChannelIdentity) -> None:
        with self._lock:
            if self.get_subject(subject_id) is None:
                raise ValueError(f"unknown subject {subject_id!r}")
            owner = self._alias_owner(alias)
            if owner is not None and owner != subject_id:
                raise ValueError(
                    f"alias ({alias.platform!r}, {alias.external_id!r}) "
                    f"already belongs to {owner!r}"
                )
            profile = self._profiles.load(subject_id)
            if profile is not None:
                item = {
                    "platform": alias.platform,
                    "external_id": alias.external_id,
                }
                if item not in profile.aliases:
                    profile.aliases.append(item)
                    self._save_relationship(profile)
            else:
                existing = self._subjects.get(subject_id) or Subject(
                    id=subject_id, kind="human", aliases=[]
                )
                if alias not in existing.aliases:
                    self._subjects[subject_id] = Subject(
                        id=existing.id,
                        kind=existing.kind,
                        aliases=[*existing.aliases, alias],
                    )

    def _alias_owner(self, alias: ChannelIdentity) -> str | None:
        for profile in self._profiles.list_profiles():
            for item in profile.aliases:
                if (
                    isinstance(item, dict)
                    and item.get("platform") == alias.platform
                    and item.get("external_id") == alias.external_id
                ):
                    return profile.person_id
        for subject in self._subjects.values():
            for existing in subject.aliases:
                if (
                    existing.platform == alias.platform
                    and existing.external_id == alias.external_id
                ):
                    return subject.id
        return None

    # -- records -----------------------------------------------------------

    def insert_record(self, record: RelationshipRecord) -> None:
        with self._lock:
            target = self.get_subject(record.target_subject_id)
            profile = self._profiles.load(record.target_subject_id)
            if profile is None:
                profile = PersonProfile(
                    person_id=record.target_subject_id,
                    subject_kind=target.kind if target is not None else "human",
                    owner_id=record.owner_id,
                    aliases=(
                        [
                            {"platform": a.platform, "external_id": a.external_id}
                            for a in target.aliases
                        ]
                        if target is not None
                        else []
                    ),
                )
                self._profiles._profiles[profile.person_id] = profile
            profile.owner_id = record.owner_id
            profile.relationship = {
                "record_id": record.id,
                "owner_id": record.owner_id,
                "target_subject_id": record.target_subject_id,
                "created_at": record.created_at,
                "subjective_state": _state_to_dict(record.subjective_state),
                "subjective_state_updated_at": record.created_at,
                "assessments": [],
                "other_attitude_estimate": None,
            }
            profile.relationship_history = []
            self._save_relationship(profile)

    def get_record(
        self, target_subject_id: str, owner_id: str | None = None
    ) -> RelationshipRecord | None:
        with self._lock:
            profile = self._profiles.load(target_subject_id)
            if profile is None or not isinstance(profile.relationship, dict):
                return None
            if owner_id is not None and profile.relationship.get("owner_id") != owner_id:
                return None
            return self._record_from_profile(profile)

    def get_record_by_id(self, record_id: str) -> RelationshipRecord | None:
        with self._lock:
            profile = self._profile_for_record(record_id)
            return self._record_from_profile(profile) if profile else None

    def list_records(self, owner_id: str | None = None) -> list[RelationshipRecord]:
        with self._lock:
            records = []
            for profile in self._profiles.list_profiles():
                if not isinstance(profile.relationship, dict):
                    continue
                if owner_id is not None and profile.relationship.get("owner_id") != owner_id:
                    continue
                records.append(self._record_from_profile(profile))
            records.sort(key=lambda record: (record.created_at, record.id))
            return records

    # -- state, assessments, attitude, history -----------------------------

    def save_subjective_state(
        self, record_id: str, state: SubjectiveState, updated_at: str
    ) -> None:
        with self._lock:
            profile = self._profile_for_record(record_id)
            if profile is None:
                return
            profile.relationship["subjective_state"] = _state_to_dict(state)
            profile.relationship["subjective_state_updated_at"] = updated_at
            self._save_relationship(profile, updated_at)

    def load_subjective_state(self, record_id: str) -> SubjectiveState | None:
        record = self.get_record_by_id(record_id)
        return record.subjective_state if record is not None else None

    def upsert_assessment(
        self, record_id: str, assessment: RelationshipAssessment
    ) -> None:
        with self._lock:
            profile = self._profile_for_record(record_id)
            if profile is None:
                return
            assessments = [
                item
                for item in profile.relationship.get("assessments") or ()
                if item.get("type_id") != assessment.type_id
            ]
            assessments.append(_assessment_to_dict(assessment))
            assessments.sort(key=lambda item: item.get("type_id", ""))
            profile.relationship["assessments"] = assessments
            self._save_relationship(profile, assessment.assessed_at)

    def load_assessments(self, record_id: str) -> list[RelationshipAssessment]:
        record = self.get_record_by_id(record_id)
        return list(record.assessments) if record is not None else []

    def save_attitude(self, record_id: str, estimate: AttitudeEstimate) -> None:
        with self._lock:
            profile = self._profile_for_record(record_id)
            if profile is None:
                return
            profile.relationship["other_attitude_estimate"] = _attitude_to_dict(
                estimate
            )
            self._save_relationship(profile, estimate.assessed_at)

    def load_attitude(self, record_id: str) -> AttitudeEstimate | None:
        record = self.get_record_by_id(record_id)
        return record.other_attitude_estimate if record is not None else None

    def append_change(self, record_id: str, change: RelationshipChange) -> None:
        with self._lock:
            profile = self._profile_for_record(record_id)
            if profile is None:
                return
            profile.relationship_history.append(_change_to_dict(change))
            self._save_relationship(profile, change.changed_at)

    def get_changes(self, record_id: str) -> list[RelationshipChange]:
        record = self.get_record_by_id(record_id)
        return list(record.history) if record is not None else []

    # -- maintenance -------------------------------------------------------

    def export_dict(self) -> dict:
        return {
            "schema_version": 1,
            "subjects": [
                {
                    "id": subject.id,
                    "kind": subject.kind,
                    "aliases": [
                        {"platform": alias.platform, "external_id": alias.external_id}
                        for alias in subject.aliases
                    ],
                }
                for subject in (
                    self.get_subject(record.target_subject_id)
                    for record in self.list_records()
                )
                if subject is not None
            ],
            "records": [
                {
                    "id": record.id,
                    "owner_id": record.owner_id,
                    "target_subject_id": record.target_subject_id,
                    "created_at": record.created_at,
                    "subjective_state": _state_to_dict(record.subjective_state),
                    "assessments": [
                        _assessment_to_dict(a) for a in record.assessments
                    ],
                    "other_attitude_estimate": _attitude_to_dict(
                        record.other_attitude_estimate
                    ),
                    "history": [_change_to_dict(c) for c in record.history],
                }
                for record in self.list_records()
            ],
        }

    def close(self) -> None:
        with self._lock:
            if self._dirty:
                dirty = list(self._dirty)
                self._dirty.clear()
                for person_id in dirty:
                    profile = self._profiles._profiles.get(person_id)
                    if profile is not None:
                        self._flush(profile)

    def __enter__(self) -> "ProfileStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
