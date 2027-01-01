"""Mutual explicit confirmation (§5.1) and other-attitude estimation (§4).

Pure domain logic, no I/O and no store dependency. Evidence existence is
injected as a callable so this module never imports the Memory boundary (§9);
the caller owns that resolution.

Two distinct concerns live here:

* **Mutual explicit confirmation** requires an affirmative, evidenced
  expression from *each* party. One party saying "we are together" is only
  evidence of that party's view. A valid decline from either side blocks
  satisfaction (§5.1).
* **Other-attitude estimate** is the persona's fallible belief about the target. It is
  independent of the persona's ``SubjectiveState``: it must not mirror affinity/trust
  and must not infer reciprocity. No evidence means ``unknown`` / ``None``,
  never a fabricated neutral (§4).
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from nacremancer.relationship.models import (
    ATTITUDE_ESTIMATES,
    CONFIRMATION_INTENTS,
    AttitudeEstimate,
    PartyConfirmation,
)

__all__ = [
    "ConfirmationResult",
    "assess_attitude",
    "evaluate_mutual_confirmation",
    "mutual_confirmation_satisfied",
    "revise_attitude",
    "validate_confidence",
]

_AFFIRM = "affirm"
_DECLINE = "decline"

EvidenceResolver = Callable[[str], bool] | None


@dataclass(frozen=True)
class ConfirmationResult:
    """Outcome of evaluating mutual explicit confirmation (§5.1)."""

    satisfied: bool
    affirming_parties: tuple[str, ...]
    missing_parties: tuple[str, ...]
    valid_confirmations: tuple[PartyConfirmation, ...]
    reasons: tuple[str, ...]


def _resolver_accepts(resolver: Callable[[str], bool], evidence_id: str) -> bool:
    """Fail closed: an unavailable/failing resolver never verifies evidence."""
    try:
        return bool(resolver(evidence_id))
    except Exception:  # fail closed on any resolver failure
        return False


def evaluate_mutual_confirmation(
    owner_id: str,
    target_id: str,
    confirmations: Iterable[PartyConfirmation],
    evidence_exists: EvidenceResolver,
) -> ConfirmationResult:
    """Evaluate whether owner and target have both affirmed, with evidence.

    A confirmation counts only when all of the following hold:

    * its ``party_id`` is exactly ``owner_id`` or ``target_id`` (unrelated
      parties are ignored);
    * its ``intent`` is one of ``CONFIRMATION_INTENTS``;
    * its ``evidence_id`` resolves to existing evidence.

    Both parties must contribute an ``affirm``. Any valid ``decline`` from
    either party blocks satisfaction even if both parties also affirmed.
    """
    required = tuple(dict.fromkeys((owner_id, target_id)))
    if confirmations is None:  # defensive: callers may pass an empty optional
        confirmations = ()

    if evidence_exists is None:
        return ConfirmationResult(
            satisfied=False,
            affirming_parties=(),
            missing_parties=required,
            valid_confirmations=(),
            reasons=(
                "evidence resolver unavailable; confirmations cannot be verified",
            ),
        )

    valid: list[PartyConfirmation] = []
    for confirmation in confirmations:
        if not isinstance(confirmation, PartyConfirmation):
            continue
        if confirmation.party_id not in required:
            continue
        if confirmation.intent not in CONFIRMATION_INTENTS:
            continue
        if not _resolver_accepts(evidence_exists, confirmation.evidence_id):
            continue
        valid.append(confirmation)

    affirmations = {c.party_id for c in valid if c.intent == _AFFIRM}
    declines = {c.party_id for c in valid if c.intent == _DECLINE}

    affirming = tuple(party for party in required if party in affirmations)
    missing = tuple(party for party in required if party not in affirmations)

    reasons: list[str] = []
    if declines:
        blocked = ", ".join(repr(party) for party in sorted(declines))
        reasons.append(f"decline from {blocked} blocks mutual confirmation")
    for party in missing:
        reasons.append(f"missing affirmative confirmation from {party!r}")

    return ConfirmationResult(
        satisfied=not declines and not missing,
        affirming_parties=affirming,
        missing_parties=missing,
        valid_confirmations=tuple(valid),
        reasons=tuple(reasons),
    )


def mutual_confirmation_satisfied(
    owner_id: str,
    target_id: str,
    confirmations: Iterable[PartyConfirmation],
    evidence_exists: EvidenceResolver,
) -> bool:
    """Convenience wrapper for callers that only need the verdict."""
    return evaluate_mutual_confirmation(
        owner_id, target_id, confirmations, evidence_exists
    ).satisfied


# -- other-attitude estimate (§4) -------------------------------------------


def validate_confidence(value: float | None) -> float | None:
    """Validate an attitude confidence, returning ``None`` or a float in 0..1.

    ``None`` means "no confidence estimate". Non-numeric values, booleans,
    non-finite values (``NaN``/``inf``), and values outside ``0..1`` raise
    ``ValueError``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"confidence must be a number or None, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"confidence must be finite, got {value!r}")
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"confidence must be between 0.0 and 1.0, got {value!r}")
    return number


def _validated_evidence_ids(
    evidence_ids: Iterable[str] | None,
    evidence_exists: EvidenceResolver,
) -> tuple[str, ...]:
    """Validate and freeze evidence ids; every id must resolve if any are given."""
    if evidence_ids is None:
        return ()
    if isinstance(evidence_ids, str):
        raise TypeError("evidence_ids must be an iterable of ids, not a string")
    try:
        raw_ids = tuple(evidence_ids)
    except TypeError:
        raise TypeError("evidence_ids must be an iterable of ids") from None

    ids: list[str] = []
    for evidence_id in raw_ids:
        if not isinstance(evidence_id, str) or not evidence_id:
            raise ValueError(
                f"evidence id must be a non-empty string, got {evidence_id!r}"
            )
        ids.append(evidence_id)

    if not ids:
        return ()

    if evidence_exists is None:
        raise ValueError("cannot verify evidence ids without an evidence resolver")
    for evidence_id in ids:
        if not _resolver_accepts(evidence_exists, evidence_id):
            raise ValueError(f"unknown evidence id {evidence_id!r}")
    return tuple(ids)


def assess_attitude(
    *,
    estimate: str = "unknown",
    confidence: float | None = None,
    evidence_ids: Iterable[str] | None = (),
    evidence_exists: EvidenceResolver = None,
) -> AttitudeEstimate:
    """Build the persona's estimate of how the target regards the persona (§4).

    The estimate is an epistemic belief, not the target's verified state.
    Accepted estimates are those in ``ATTITUDE_ESTIMATES``. Evidence ids must
    resolve through ``evidence_exists``; supplying ids without a resolver is
    rejected as unverifiable.

    With no evidence ids the result is forced to ``unknown`` with ``None``
    confidence — never a fabricated neutral. The function never reads the persona's
    ``SubjectiveState``, so affinity/trust cannot leak into this estimate.
    """
    if not isinstance(estimate, str) or estimate not in ATTITUDE_ESTIMATES:
        raise ValueError(
            f"invalid attitude estimate {estimate!r}; "
            f"expected one of {ATTITUDE_ESTIMATES}"
        )
    checked_confidence = validate_confidence(confidence)
    checked_ids = _validated_evidence_ids(evidence_ids, evidence_exists)

    if not checked_ids:
        return AttitudeEstimate(
            estimate="unknown",
            confidence=None,
            evidence_ids=(),
            assessed_at=None,
        )
    return AttitudeEstimate(
        estimate=estimate,
        confidence=checked_confidence,
        evidence_ids=checked_ids,
        assessed_at=None,
    )


def _attitude_snapshot(estimate: AttitudeEstimate | None) -> dict | None:
    """Plain, JSON-serializable snapshot preserving a prior estimate."""
    if estimate is None:
        return None
    return {
        "estimate": estimate.estimate,
        "confidence": estimate.confidence,
        "evidence_ids": list(estimate.evidence_ids),
        "assessed_at": estimate.assessed_at,
    }


def revise_attitude(
    previous: AttitudeEstimate | None,
    *,
    estimate: str,
    confidence: float | None,
    evidence_ids: Iterable[str] | None,
    evidence_exists: EvidenceResolver,
) -> tuple[AttitudeEstimate, dict]:
    """Revise the estimate, returning the new value and a change record.

    New evidence may change the estimate, lower confidence, or set it back to
    ``unknown`` (for example when no evidence remains). The previous estimate
    is always captured inside the change dict so history records what was
    superseded; nothing is last-write-wins erased here.
    """
    revised = assess_attitude(
        estimate=estimate,
        confidence=confidence,
        evidence_ids=evidence_ids,
        evidence_exists=evidence_exists,
    )
    change = {
        "other_attitude_estimate": {
            "previous": _attitude_snapshot(previous),
            "new": _attitude_snapshot(revised),
        }
    }
    return revised, change
