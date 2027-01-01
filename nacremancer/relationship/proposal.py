"""Structured relationship proposals: validate first, then commit atomically.

RELATIONSHIP.md §8.3 (partial updates), §8.4 (validation), §9 (history), §10
(contradictory evidence and revision), and §11 (``RelationshipChange``).

The module is deliberately split into two phases:

* :func:`normalize_proposal` and :func:`validate_proposal` are pure and never
  touch the store. They resolve a proposal into a fully-specified plan or
  return a list of reasons. A proposal is rejected as a whole; nothing is
  partially applied (§8.4).
* :func:`commit_proposal` writes that plan inside one store transaction and
  appends exactly one append-only history row when something meaningful
  changed.

Evidence existence is injected as ``evidence_exists`` so this module never
imports the Memory boundary (§9). ``None`` means evidence cannot be verified,
which makes any supplied evidence id invalid rather than silently accepted.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from typing import cast

from nacremancer.relationship.confirmation import (
    assess_attitude,
    evaluate_mutual_confirmation,
    validate_confidence,
)
from nacremancer.relationship.models import (
    ASSESSMENT_STATUSES,
    ATTITUDE_ESTIMATES,
    CONFIRMATION_INTENTS,
    AttitudeEstimate,
    PartyConfirmation,
    RelationshipAssessment,
    RelationshipChange,
    RelationshipRecord,
)
from nacremancer.relationship.registry import (
    MUTUAL_EXPLICIT_CONFIRMATION,
    InvalidTransition,
    UnknownRelationshipType,
    can_activate,
    get_type,
    validate_transition,
)
from nacremancer.relationship.state import DIMENSION_RANGES, apply_updates, validate_dimension
from nacremancer.relationship.profile_store import ProfileStore

PROPOSAL_FIELDS = (
    "dimension_updates",
    "relationship_assessments",
    "other_attitude_estimate",
    "evidence_ids",
    "reason",
    "source",
)

# A proposal source is controlled by the caller, never invented by the model
# (§9). The model may not claim that a human explicitly confirmed something.
CONTROLLED_SOURCES = ("model_proposal", "explicit_confirmation")
DEFAULT_SOURCE = "model_proposal"

_ASSESSMENT_FIELDS = frozenset(
    {
        "type_id",
        "status",
        "basis",
        "confidence",
        "evidence_ids",
        "confirmations",
        "assessed_at",
    }
)
_CONFIRMATION_FIELDS = frozenset({"party_id", "evidence_id", "intent", "recorded_at"})
_ATTITUDE_FIELDS = frozenset({"estimate", "confidence", "evidence_ids", "assessed_at"})
_DIMENSION_UPDATE_FIELDS = frozenset({"value", "confidence", "evidence_ids"})
_DECLINE = "decline"

__all__ = [
    "CONTROLLED_SOURCES",
    "DEFAULT_SOURCE",
    "PROPOSAL_FIELDS",
    "ProposalRejected",
    "ProposalResult",
    "RelationshipProposal",
    "build_change",
    "commit_proposal",
    "normalize_proposal",
    "validate_proposal",
]


class ProposalRejected(ValueError):
    """Raised when a proposal is malformed or unsupported (§8.4).

    ``reasons`` carries every problem found so a caller can log or display a
    complete rejection instead of only the first failure.
    """

    def __init__(self, reasons: str | Iterable[str]) -> None:
        if isinstance(reasons, str):
            reasons = (reasons,)
        self.reasons: tuple[str, ...] = tuple(reasons)
        message = "; ".join(self.reasons) if self.reasons else "proposal rejected"
        super().__init__(message)


@dataclass(frozen=True)
class ProposalResult:
    """Outcome of a successful (or no-op) proposal commit."""

    changed_fields: tuple[str, ...]
    changes: dict
    history_recorded: bool


@dataclass(frozen=True)
class RelationshipProposal:
    """Plain proposal shape accepted by :func:`normalize_proposal`.

    A mapping with the same keys is equally valid; this dataclass just gives
    callers a typed option. It performs no validation on construction.
    """

    dimension_updates: dict = field(default_factory=dict)
    relationship_assessments: list = field(default_factory=list)
    other_attitude_estimate: dict | None = None
    evidence_ids: list = field(default_factory=list)
    reason: str | None = None
    source: str = DEFAULT_SOURCE

    def as_dict(self) -> dict:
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

    @classmethod
    def from_dict(cls, raw) -> RelationshipProposal:
        return cls(**normalize_proposal(raw))


# -- coercion and normalization ---------------------------------------------


def _coerce_mapping(value, *, field_name: str) -> dict:
    """Return a plain dict for a mapping, ``as_dict()`` object, or dataclass."""
    if isinstance(value, Mapping):
        return dict(value)
    as_dict_method = getattr(value, "as_dict", None)
    if callable(as_dict_method):
        try:
            converted = as_dict_method()
        except Exception as exc:
            raise ProposalRejected(f"{field_name} as_dict() failed: {exc}") from exc
        if isinstance(converted, Mapping):
            return dict(converted)
        raise ProposalRejected(
            f"{field_name} as_dict() must return a mapping, "
            f"got {type(converted).__name__}"
        )
    if is_dataclass(value) and not isinstance(value, type):
        converted = asdict(value)
        if isinstance(converted, Mapping):
            return dict(converted)
        raise ProposalRejected(
            f"{field_name} dataclass must serialize to a mapping, "
            f"got {type(converted).__name__}"
        )
    raise ProposalRejected(
        f"{field_name} must be a mapping, got {type(value).__name__}"
    )


def _sequence(value, *, field_name: str) -> list:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise ProposalRejected(
            f"{field_name} must be a list, got {type(value).__name__}"
        )
    return list(value)


def normalize_proposal(raw) -> dict:
    """Coerce a proposal into a fully-defaulted dict, rejecting malformed input.

    Accepts a mapping, an object with ``as_dict()``, or a dataclass. Unknown
    top-level fields and wrong container types are rejected as a whole; missing
    fields receive the documented defaults (§8.3). The returned dict always has
    exactly :data:`PROPOSAL_FIELDS`.
    """
    data = _coerce_mapping(raw, field_name="proposal")

    unknown = [
        key for key in data if not isinstance(key, str) or key not in PROPOSAL_FIELDS
    ]
    if unknown:
        names = sorted(str(key) for key in unknown)
        raise ProposalRejected(f"unknown proposal field(s): {names}")

    dimension_updates = data.get("dimension_updates", {})
    if not isinstance(dimension_updates, Mapping):
        raise ProposalRejected(
            "dimension_updates must be a mapping of dimension -> value, "
            f"got {type(dimension_updates).__name__}"
        )

    raw_assessments = data.get("relationship_assessments", [])
    assessments = []
    for index, item in enumerate(
        _sequence(raw_assessments, field_name="relationship_assessments")
    ):
        assessments.append(
            _coerce_mapping(item, field_name=f"relationship_assessments[{index}]")
        )

    raw_attitude = data.get("other_attitude_estimate")
    if raw_attitude is not None:
        raw_attitude = _coerce_mapping(
            raw_attitude, field_name="other_attitude_estimate"
        )

    raw_evidence = data.get("evidence_ids", [])
    evidence_ids = []
    for index, evidence_id in enumerate(
        _sequence(raw_evidence, field_name="evidence_ids")
    ):
        if not isinstance(evidence_id, str) or not evidence_id:
            raise ProposalRejected(
                f"evidence_ids[{index}] must be a non-empty string, got {evidence_id!r}"
            )
        evidence_ids.append(evidence_id)

    reason = data.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise ProposalRejected(
            f"reason must be a string or None, got {type(reason).__name__}"
        )

    source = data.get("source", DEFAULT_SOURCE)
    if not isinstance(source, str) or source not in CONTROLLED_SOURCES:
        raise ProposalRejected(
            f"source must be one of {CONTROLLED_SOURCES}, got {source!r}"
        )

    return {
        "dimension_updates": dict(dimension_updates),
        "relationship_assessments": assessments,
        "other_attitude_estimate": raw_attitude,
        "evidence_ids": evidence_ids,
        "reason": reason,
        "source": source,
    }


# -- small validation helpers ------------------------------------------------


def _iso_time(clock) -> str:
    try:
        value = clock() if callable(clock) else clock
    except Exception:  # a broken clock must not crash validation
        value = None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC).isoformat()
        return value.astimezone(UTC).isoformat()
    if isinstance(value, str) and value:
        return value
    return datetime.now(UTC).isoformat()


def _resolve_evidence(
    ids,
    *,
    field_name: str,
    evidence_exists,
    reasons: list[str],
) -> tuple[str, ...]:
    """Validate and resolve evidence ids. Unknown/unverifiable ids add reasons."""
    if ids is None:
        return ()
    if isinstance(ids, (str, bytes, bytearray)):
        reasons.append(
            f"{field_name} must be an iterable of evidence ids, not a string"
        )
        return ()
    try:
        raw_ids = tuple(ids)
    except TypeError:
        reasons.append(f"{field_name} must be an iterable of evidence ids")
        return ()

    cleaned: list[str] = []
    for evidence_id in raw_ids:
        if not isinstance(evidence_id, str) or not evidence_id:
            reasons.append(
                f"{field_name} contains an invalid evidence id: {evidence_id!r}"
            )
            continue
        cleaned.append(evidence_id)

    if not cleaned:
        return ()
    if evidence_exists is None:
        reasons.append(
            f"{field_name}: cannot verify evidence ids without an evidence resolver"
        )
        return ()

    verified: list[str] = []
    for evidence_id in cleaned:
        try:
            exists = bool(evidence_exists(evidence_id))
        except Exception:  # fail closed on resolver failure
            exists = False
        if exists:
            verified.append(evidence_id)
        else:
            reasons.append(f"{field_name}: unknown evidence id {evidence_id!r}")
    return tuple(verified)


def _unique_ids(ids: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for evidence_id in ids:
        if evidence_id not in seen:
            seen.add(evidence_id)
            ordered.append(evidence_id)
    return tuple(ordered)


def _validate_confirmations(
    raw,
    *,
    type_id: str,
    now_iso: str,
    evidence_exists,
    reasons: list[str],
) -> tuple[PartyConfirmation, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Iterable):
        reasons.append(f"assessment {type_id!r} confirmations must be a sequence")
        return ()

    confirmations: list[PartyConfirmation] = []
    seen: dict[tuple[str, str], PartyConfirmation] = {}
    for index, item in enumerate(raw):
        try:
            data = _coerce_mapping(
                item, field_name=f"assessment {type_id!r} confirmation[{index}]"
            )
        except ProposalRejected as exc:
            reasons.extend(exc.reasons)
            continue

        unknown = set(data) - _CONFIRMATION_FIELDS
        if unknown:
            reasons.append(
                f"assessment {type_id!r} confirmation[{index}] has unknown "
                f"field(s): {sorted(map(str, unknown))}"
            )
            continue

        party_id = data.get("party_id")
        evidence_id = data.get("evidence_id")
        intent = data.get("intent")
        recorded_at = data.get("recorded_at", now_iso)

        valid = True
        if not isinstance(party_id, str) or not party_id:
            reasons.append(
                f"assessment {type_id!r} confirmation[{index}] party_id must be "
                "a non-empty string"
            )
            valid = False
        if not isinstance(evidence_id, str) or not evidence_id:
            reasons.append(
                f"assessment {type_id!r} confirmation[{index}] evidence_id must "
                "be a non-empty string"
            )
            valid = False
        if not isinstance(intent, str) or intent not in CONFIRMATION_INTENTS:
            reasons.append(
                f"assessment {type_id!r} confirmation[{index}] intent must be "
                f"one of {CONFIRMATION_INTENTS}"
            )
            valid = False
        if not isinstance(recorded_at, str) or not recorded_at:
            reasons.append(
                f"assessment {type_id!r} confirmation[{index}] recorded_at must "
                "be a non-empty string"
            )
            valid = False
        if not valid:
            continue
        party_id = cast(str, party_id)
        evidence_id = cast(str, evidence_id)
        intent = cast(str, intent)
        recorded_at = cast(str, recorded_at)

        verified = _resolve_evidence(
            [evidence_id],
            field_name=f"assessment {type_id!r} confirmation evidence",
            evidence_exists=evidence_exists,
            reasons=reasons,
        )
        if not verified:
            continue

        key = (party_id, evidence_id)
        existing = seen.get(key)
        if existing is not None:
            if existing.intent != intent:
                reasons.append(
                    f"assessment {type_id!r} has conflicting confirmations for "
                    f"party {party_id!r} and evidence {evidence_id!r}"
                )
            continue

        confirmation = PartyConfirmation(
            party_id=party_id,
            evidence_id=evidence_id,
            intent=intent,
            recorded_at=recorded_at,
        )
        seen[key] = confirmation
        confirmations.append(confirmation)

    return tuple(confirmations)


def _has_valid_decline(
    confirmations: Iterable[PartyConfirmation],
    *,
    owner_id: str,
    target_id: str,
    evidence_exists,
) -> bool:
    for confirmation in confirmations:
        if confirmation.intent != _DECLINE:
            continue
        if confirmation.party_id not in (owner_id, target_id):
            continue
        if evidence_exists is None:
            continue
        try:
            if evidence_exists(confirmation.evidence_id):
                return True
        except Exception:  # a failing resolver proves nothing about the decline
            continue
    return False


# -- snapshots used by change history ---------------------------------------


def _assessment_snapshot(assessment: RelationshipAssessment | None) -> dict | None:
    if assessment is None:
        return None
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


def _assessment_values(assessment: RelationshipAssessment | None):
    """Comparison key that deliberately ignores ``assessed_at``."""
    if assessment is None:
        return None
    return (
        assessment.type_id,
        assessment.status,
        assessment.basis,
        assessment.confidence,
        tuple(assessment.evidence_ids),
        tuple(
            (c.party_id, c.evidence_id, c.intent, c.recorded_at)
            for c in assessment.confirmations
        ),
    )


def _attitude_snapshot(estimate: AttitudeEstimate | None) -> dict | None:
    if estimate is None:
        return None
    return {
        "estimate": estimate.estimate,
        "confidence": estimate.confidence,
        "evidence_ids": list(estimate.evidence_ids),
        "assessed_at": estimate.assessed_at,
    }


def _attitude_values(estimate: AttitudeEstimate | None):
    """Comparison key; ``None`` and an explicit unknown are equivalent."""
    if estimate is None:
        return ("unknown", None, ())
    return (estimate.estimate, estimate.confidence, tuple(estimate.evidence_ids))


# -- validation --------------------------------------------------------------


def validate_proposal(
    record: RelationshipRecord | None,
    proposal,
    *,
    evidence_exists,
    clock,
    subject_exists=None,
) -> tuple[dict, list[str]]:
    """Resolve a proposal into a plan, returning ``(plan, reasons)``.

    No writes occur here. An empty ``reasons`` list means the plan is valid.
    Every evidence id, dimension, assessment, lifecycle step, and formation
    policy is checked before the caller is allowed to commit (§8.4).
    """
    if record is None:
        return {}, ["no relationship record exists for the proposal target"]

    plan = {
        "record_id": record.id,
        "dimension_updates": {},
        "dimension_specs": {},
        "new_state": record.subjective_state,
        "assessments": [],
        "attitude": None,
        "attitude_previous": record.other_attitude_estimate,
        "attitude_changed": False,
        "evidence_ids": (),
        "source": DEFAULT_SOURCE,
        "reason": None,
    }

    try:
        proposal = normalize_proposal(proposal)
    except ProposalRejected as exc:
        return plan, list(exc.reasons)

    reasons: list[str] = []
    plan["source"] = proposal["source"]
    plan["reason"] = proposal["reason"]
    now_iso = _iso_time(clock)

    # -- record subjects --------------------------------------------------
    if not isinstance(record.owner_id, str) or not record.owner_id:
        reasons.append("relationship record has no owner subject")
    if not isinstance(record.target_subject_id, str) or not record.target_subject_id:
        reasons.append("relationship record has no target subject")
    if subject_exists is not None:
        for role, subject_id in (
            ("owner", record.owner_id),
            ("target", record.target_subject_id),
        ):
            if not isinstance(subject_id, str) or not subject_id:
                continue
            try:
                present = bool(subject_exists(subject_id))
            except Exception:  # fail closed on lookup failure
                present = False
            if not present:
                reasons.append(f"{role} subject {subject_id!r} does not exist")

    all_evidence: list[str] = []
    all_evidence.extend(
        _resolve_evidence(
            proposal["evidence_ids"],
            field_name="evidence_ids",
            evidence_exists=evidence_exists,
            reasons=reasons,
        )
    )

    # -- subjective dimensions (§3, §8.3) --------------------------------
    flat_updates: dict[str, float | None] = {}
    dimension_specs: dict[str, dict] = {}
    dimension_error = False

    for name, raw_spec in proposal["dimension_updates"].items():
        if not isinstance(name, str) or name not in DIMENSION_RANGES:
            reasons.append(
                f"unknown subjective dimension {name!r}; expected one of "
                f"{tuple(DIMENSION_RANGES)}"
            )
            dimension_error = True
            continue

        if isinstance(raw_spec, Mapping):
            unknown = set(raw_spec) - _DIMENSION_UPDATE_FIELDS
            if unknown:
                reasons.append(
                    f"{name} update has unknown field(s): {sorted(map(str, unknown))}"
                )
                dimension_error = True
                continue
            if "value" not in raw_spec:
                reasons.append(f"{name} update is missing its 'value'")
                dimension_error = True
                continue
            raw_value = raw_spec["value"]
            raw_confidence = raw_spec.get("confidence")
            raw_evidence = raw_spec.get("evidence_ids", ())
        else:
            raw_value = raw_spec
            raw_confidence = None
            raw_evidence = ()

        try:
            value = validate_dimension(name, raw_value)
        except (TypeError, ValueError) as exc:
            reasons.append(str(exc))
            dimension_error = True
            continue

        try:
            confidence = validate_confidence(raw_confidence)
        except (TypeError, ValueError) as exc:
            reasons.append(f"{name}: {exc}")
            dimension_error = True
            continue

        evidence_ids = _resolve_evidence(
            raw_evidence,
            field_name=f"{name} evidence_ids",
            evidence_exists=evidence_exists,
            reasons=reasons,
        )
        flat_updates[name] = value
        dimension_specs[name] = {
            "value": value,
            "confidence": confidence,
            "evidence_ids": evidence_ids,
        }
        all_evidence.extend(evidence_ids)

    if not dimension_error:
        try:
            plan["new_state"] = apply_updates(record.subjective_state, flat_updates)
        except (TypeError, ValueError) as exc:
            reasons.append(str(exc))
        else:
            plan["dimension_updates"] = flat_updates
            plan["dimension_specs"] = dimension_specs
    else:
        # The proposal will be rejected; retain only validated pieces for
        # diagnostics without constructing a partially-updated state.
        plan["dimension_updates"] = flat_updates
        plan["dimension_specs"] = dimension_specs

    # -- relationship assessments (§5, §6, §8.4) -------------------------
    seen_types: set[str] = set()
    for index, item in enumerate(proposal["relationship_assessments"]):
        unknown = set(item) - _ASSESSMENT_FIELDS
        if unknown:
            reasons.append(
                f"assessment[{index}] has unknown field(s): {sorted(map(str, unknown))}"
            )
            continue

        type_id = item.get("type_id")
        if not isinstance(type_id, str) or not type_id:
            reasons.append(f"assessment[{index}] type_id must be a non-empty string")
            continue

        if type_id in seen_types:
            reasons.append(f"duplicate assessment for relationship type {type_id!r}")
            continue
        seen_types.add(type_id)

        try:
            type_def = get_type(type_id)
        except UnknownRelationshipType as exc:
            reasons.append(str(exc))
            continue

        existing = next((a for a in record.assessments if a.type_id == type_id), None)
        current_status = existing.status if existing is not None else "candidate"

        status = item.get("status", current_status)
        if not isinstance(status, str) or status not in ASSESSMENT_STATUSES:
            reasons.append(
                f"assessment {type_id!r} has invalid status {status!r}; "
                f"expected one of {ASSESSMENT_STATUSES}"
            )
            continue

        if "basis" in item:
            basis = item["basis"]
        elif existing is not None:
            basis = existing.basis
        else:
            reasons.append(f"assessment {type_id!r} must provide a non-empty basis")
            continue
        if not isinstance(basis, str) or not basis.strip():
            reasons.append(f"assessment {type_id!r} basis must be a non-empty string")
            continue

        if "confidence" in item:
            raw_confidence = item["confidence"]
        elif existing is not None:
            raw_confidence = existing.confidence
        else:
            raw_confidence = None
        try:
            confidence = validate_confidence(raw_confidence)
        except (TypeError, ValueError) as exc:
            reasons.append(f"assessment {type_id!r}: {exc}")
            continue

        if "evidence_ids" in item:
            raw_evidence = item["evidence_ids"]
        elif existing is not None:
            raw_evidence = existing.evidence_ids
        else:
            raw_evidence = ()
        evidence_ids = _resolve_evidence(
            raw_evidence,
            field_name=f"assessment {type_id!r} evidence_ids",
            evidence_exists=evidence_exists,
            reasons=reasons,
        )

        if "confirmations" in item:
            raw_confirmations = item["confirmations"]
        elif existing is not None:
            raw_confirmations = existing.confirmations
        else:
            raw_confirmations = ()
        confirmations = _validate_confirmations(
            raw_confirmations,
            type_id=type_id,
            now_iso=now_iso,
            evidence_exists=evidence_exists,
            reasons=reasons,
        )

        if status != current_status:
            try:
                validate_transition(current_status, status)
            except InvalidTransition as exc:
                reasons.append(str(exc))
                continue

        if status == "active" and _has_valid_decline(
            confirmations,
            owner_id=record.owner_id,
            target_id=record.target_subject_id,
            evidence_exists=evidence_exists,
        ):
            reasons.append(
                f"assessment {type_id!r} cannot be active: a valid decline "
                "from a party blocks activation"
            )
            continue

        if status == "active" and current_status != "active":
            mutual_satisfied = False
            if type_def.formation_policy == MUTUAL_EXPLICIT_CONFIRMATION:
                confirmation_result = evaluate_mutual_confirmation(
                    record.owner_id,
                    record.target_subject_id,
                    confirmations,
                    evidence_exists,
                )
                mutual_satisfied = confirmation_result.satisfied
                if not mutual_satisfied:
                    detail = "; ".join(confirmation_result.reasons)
                    reasons.append(
                        f"assessment {type_id!r} cannot become active: mutual "
                        f"explicit confirmation is not satisfied"
                        + (f" ({detail})" if detail else "")
                    )
                    continue
            if not can_activate(
                type_def,
                basis=basis,
                mutual_confirmation_satisfied=mutual_satisfied,
            ):
                reasons.append(
                    f"assessment {type_id!r} cannot become active: formation "
                    f"policy {type_def.formation_policy!r} is not satisfied by "
                    f"basis {basis!r}"
                )
                continue

        assessment = RelationshipAssessment(
            type_id=type_id,
            status=status,
            basis=basis,
            confidence=confidence,
            evidence_ids=evidence_ids,
            confirmations=confirmations,
            assessed_at=now_iso,
        )
        if existing is not None and _assessment_values(existing) == _assessment_values(
            assessment
        ):
            changed = False
            assessment = existing
        else:
            changed = True

        plan["assessments"].append(
            {
                "type_id": type_id,
                "assessment": assessment,
                "previous": existing,
                "previous_snapshot": _assessment_snapshot(existing),
                "new_snapshot": _assessment_snapshot(assessment),
                "changed": changed,
            }
        )
        all_evidence.extend(evidence_ids)
        all_evidence.extend(c.evidence_id for c in confirmations)

    # -- other-attitude estimate (§4, §11) --------------------------------
    raw_attitude = proposal["other_attitude_estimate"]
    if raw_attitude is not None:
        unknown = set(raw_attitude) - _ATTITUDE_FIELDS
        if unknown:
            reasons.append(
                "other_attitude_estimate has unknown field(s): "
                f"{sorted(map(str, unknown))}"
            )
        else:
            existing_attitude = record.other_attitude_estimate
            estimate = raw_attitude.get(
                "estimate",
                existing_attitude.estimate if existing_attitude else "unknown",
            )
            if "confidence" in raw_attitude:
                raw_confidence = raw_attitude["confidence"]
            elif existing_attitude is not None:
                raw_confidence = existing_attitude.confidence
            else:
                raw_confidence = None
            if "evidence_ids" in raw_attitude:
                raw_evidence = raw_attitude["evidence_ids"]
            elif existing_attitude is not None:
                raw_evidence = existing_attitude.evidence_ids
            else:
                raw_evidence = ()

            valid = True
            if not isinstance(estimate, str) or estimate not in ATTITUDE_ESTIMATES:
                reasons.append(
                    f"invalid attitude estimate {estimate!r}; expected one of "
                    f"{ATTITUDE_ESTIMATES}"
                )
                valid = False
            try:
                confidence = validate_confidence(raw_confidence)
            except ValueError as exc:
                reasons.append(str(exc))
                confidence = None
                valid = False
            attitude_evidence = _resolve_evidence(
                raw_evidence,
                field_name="other_attitude_estimate evidence_ids",
                evidence_exists=evidence_exists,
                reasons=reasons,
            )

            if valid:
                try:
                    revised = assess_attitude(
                        estimate=estimate,
                        confidence=confidence,
                        evidence_ids=attitude_evidence,
                        evidence_exists=evidence_exists,
                    )
                except (TypeError, ValueError) as exc:
                    reasons.append(str(exc))
                else:
                    if existing_attitude is not None and _attitude_values(
                        existing_attitude
                    ) == _attitude_values(revised):
                        plan["attitude"] = existing_attitude
                        plan["attitude_changed"] = False
                    else:
                        plan["attitude"] = AttitudeEstimate(
                            estimate=revised.estimate,
                            confidence=revised.confidence,
                            evidence_ids=revised.evidence_ids,
                            assessed_at=now_iso,
                        )
                        plan["attitude_changed"] = True
                    all_evidence.extend(attitude_evidence)

    plan["evidence_ids"] = _unique_ids(all_evidence)
    return plan, reasons


# -- change history and commit ----------------------------------------------


def build_change(plan: dict, record: RelationshipRecord, now: str) -> dict:
    """Build the previous/new map for one history row.

    Only meaningful changes are included; identical values are skipped so a
    no-op proposal produces an empty dict. Previous values are always retained,
    so new evidence never erases the old assessment (§10).
    """
    del now  # the caller supplies the timestamp to the history row itself
    changes: dict = {}

    for name, value in plan.get("dimension_updates", {}).items():
        previous = getattr(record.subjective_state, name, None)
        if previous != value:
            changes[name] = {"previous": previous, "new": value}

    for item in plan.get("assessments", []):
        if not item.get("changed"):
            continue
        type_id = item["type_id"]
        # Relationship types are normally safe top-level keys. Prefix only the
        # rare collision so a custom type id cannot shadow a dimension or the
        # attitude estimate.
        key = type_id
        if key in DIMENSION_RANGES or key == "other_attitude_estimate":
            key = f"assessment:{type_id}"
        changes[key] = {
            "previous": item.get("previous_snapshot"),
            "new": item.get("new_snapshot"),
        }

    attitude = plan.get("attitude")
    if plan.get("attitude_changed") and attitude is not None:
        changes["other_attitude_estimate"] = {
            "previous": _attitude_snapshot(plan.get("attitude_previous")),
            "new": _attitude_snapshot(attitude),
        }

    return changes


def _history_confidence(plan: dict) -> float | None:
    values: list[float] = []
    for spec in plan.get("dimension_specs", {}).values():
        confidence = spec.get("confidence")
        if confidence is not None:
            values.append(confidence)
    for item in plan.get("assessments", []):
        if not item.get("changed"):
            continue
        confidence = item["assessment"].confidence
        if confidence is not None:
            values.append(confidence)
    if plan.get("attitude_changed"):
        attitude = plan.get("attitude")
        if attitude is not None and attitude.confidence is not None:
            values.append(attitude.confidence)
    return max(values) if values else None


def commit_proposal(
    store: ProfileStore,
    record: RelationshipRecord,
    plan: dict,
    now: str,
) -> ProposalResult:
    """Write a validated plan atomically and append one history row.

    All writes happen inside a single store transaction. If any write fails,
    the transaction rolls back and no dimension, assessment, attitude, or
    history change survives. A plan with no meaningful changes writes nothing.
    """
    changes = build_change(plan, record, now)
    if not changes:
        return ProposalResult(changed_fields=(), changes={}, history_recorded=False)

    history = RelationshipChange(
        changed_at=now,
        changes=changes,
        evidence_ids=plan.get("evidence_ids", ()),
        source=plan.get("source", DEFAULT_SOURCE),
        reason=plan.get("reason"),
        confidence=_history_confidence(plan),
    )
    state_changed = any(name in changes for name in plan.get("dimension_updates", {}))

    with store.transaction():
        if state_changed:
            store.save_subjective_state(record.id, plan["new_state"], now)
        for item in plan.get("assessments", []):
            if item.get("changed"):
                store.upsert_assessment(record.id, item["assessment"])
        if plan.get("attitude_changed") and plan.get("attitude") is not None:
            store.save_attitude(record.id, plan["attitude"])
        store.append_change(record.id, history)

    return ProposalResult(
        changed_fields=tuple(changes),
        changes=changes,
        history_recorded=True,
    )
