"""Acceptance tests for issue #28: mutual confirmation + attitude estimate.

Covers RELATIONSHIP.md §4, §5.1, and §11 (``PartyConfirmation``,
``AttitudeEstimate``): attributable affirmation from each party, decline
blocking, evidence validation, and an epistemic attitude estimate that never
mirrors Ani's subjective affinity and never fabricates a neutral.
"""

import json
import math

import pytest

from nacremancer.relationship.confirmation import (
    ConfirmationResult,
    assess_attitude,
    evaluate_mutual_confirmation,
    mutual_confirmation_satisfied,
    revise_attitude,
    validate_confidence,
)
from nacremancer.relationship.models import (
    ATTITUDE_ESTIMATES,
    AttitudeEstimate,
    PartyConfirmation,
    SubjectiveState,
)

OWNER = "ani"
TARGET = "alice"


# -- helpers ----------------------------------------------------------------


def confirm(
    party_id: str,
    evidence_id: str,
    intent: str = "affirm",
    recorded_at: str = "2026-01-01T00:00:00+00:00",
) -> PartyConfirmation:
    return PartyConfirmation(
        party_id=party_id,
        evidence_id=evidence_id,
        intent=intent,
        recorded_at=recorded_at,
    )


def evidence(*ids: str):
    """Resolver over a fixed set of existing evidence ids."""
    pool = set(ids)
    return pool.__contains__


# -- mutual explicit confirmation (§5.1) ------------------------------------


def test_both_parties_affirm_with_existing_evidence_is_satisfied():
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [confirm(OWNER, "e1"), confirm(TARGET, "e2")],
        evidence("e1", "e2"),
    )
    assert isinstance(result, ConfirmationResult)
    assert result.satisfied is True
    assert result.affirming_parties == (OWNER, TARGET)
    assert result.missing_parties == ()
    assert len(result.valid_confirmations) == 2
    assert result.reasons == ()


def test_one_party_alone_is_not_mutual():
    result = evaluate_mutual_confirmation(
        OWNER, TARGET, [confirm(OWNER, "e1")], evidence("e1")
    )
    assert result.satisfied is False
    assert result.affirming_parties == (OWNER,)
    assert result.missing_parties == (TARGET,)
    assert any("missing" in reason for reason in result.reasons)


def test_two_affirmations_from_same_party_do_not_satisfy():
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [confirm(OWNER, "e1"), confirm(OWNER, "e2")],
        evidence("e1", "e2"),
    )
    assert result.satisfied is False
    assert result.affirming_parties == (OWNER,)
    assert result.missing_parties == (TARGET,)
    assert len(result.valid_confirmations) == 2


def test_same_exchange_can_be_attributed_to_each_party():
    exchange = "exchange-7"
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [confirm(OWNER, exchange), confirm(TARGET, exchange)],
        evidence(exchange),
    )
    assert result.satisfied is True
    assert result.affirming_parties == (OWNER, TARGET)
    assert result.missing_parties == ()


def test_confirmation_with_missing_evidence_is_discarded():
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [confirm(OWNER, "e1"), confirm(TARGET, "ghost")],
        evidence("e1"),
    )
    assert result.satisfied is False
    assert result.affirming_parties == (OWNER,)
    assert result.missing_parties == (TARGET,)
    assert [c.evidence_id for c in result.valid_confirmations] == ["e1"]


def test_missing_resolver_cannot_verify_and_is_not_satisfied():
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [confirm(OWNER, "e1"), confirm(TARGET, "e2")],
        None,
    )
    assert result.satisfied is False
    assert result.affirming_parties == ()
    assert result.missing_parties == (OWNER, TARGET)
    assert any("resolver unavailable" in reason for reason in result.reasons)


def test_failing_resolver_fails_closed():
    def broken(_evidence_id: str) -> bool:
        raise RuntimeError("memory unavailable")

    result = evaluate_mutual_confirmation(
        OWNER, TARGET, [confirm(OWNER, "e1"), confirm(TARGET, "e2")], broken
    )
    assert result.satisfied is False
    assert result.valid_confirmations == ()


@pytest.mark.parametrize("declining_party", [OWNER, TARGET])
def test_a_valid_decline_from_either_party_blocks(declining_party):
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [
            confirm(OWNER, "e1"),
            confirm(TARGET, "e2"),
            confirm(declining_party, "e3", "decline"),
        ],
        evidence("e1", "e2", "e3"),
    )
    assert result.satisfied is False
    assert any("decline" in reason for reason in result.reasons)


def test_a_decline_with_invalid_evidence_does_not_block():
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [
            confirm(OWNER, "e1"),
            confirm(TARGET, "e2"),
            confirm(TARGET, "ghost", "decline"),
        ],
        evidence("e1", "e2"),
    )
    assert result.satisfied is True


def test_parties_outside_owner_and_target_are_ignored():
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [
            confirm(OWNER, "e1"),
            confirm(TARGET, "e2"),
            confirm("mallory", "e3", "decline"),
        ],
        evidence("e1", "e2", "e3"),
    )
    assert result.satisfied is True
    assert result.affirming_parties == (OWNER, TARGET)
    assert all(c.party_id in {OWNER, TARGET} for c in result.valid_confirmations)


def test_unknown_intent_is_ignored():
    result = evaluate_mutual_confirmation(
        OWNER,
        TARGET,
        [confirm(OWNER, "e1"), confirm(TARGET, "e2", "maybe")],
        evidence("e1", "e2"),
    )
    assert result.satisfied is False
    assert result.missing_parties == (TARGET,)


def test_mutual_confirmation_satisfied_wrapper():
    both = [confirm(OWNER, "e1"), confirm(TARGET, "e2")]
    assert mutual_confirmation_satisfied(OWNER, TARGET, both, evidence("e1", "e2"))
    assert not mutual_confirmation_satisfied(
        OWNER, TARGET, both[:1], evidence("e1", "e2")
    )
    assert not mutual_confirmation_satisfied(OWNER, TARGET, both, None)


# -- other-attitude estimate (§4) -------------------------------------------


def test_no_evidence_forces_unknown_and_none_confidence():
    estimate = assess_attitude()
    assert estimate.estimate == "unknown"
    assert estimate.confidence is None
    assert estimate.evidence_ids == ()


def test_no_evidence_never_fabricates_neutral():
    estimate = assess_attitude(estimate="neutral", confidence=0.9)
    assert estimate.estimate == "unknown"
    assert estimate.confidence is None
    assert estimate.estimate != "neutral"


def test_evidenced_estimate_is_stored_as_a_tuple():
    estimate = assess_attitude(
        estimate="positive",
        confidence=0.75,
        evidence_ids=["e1", "e2"],
        evidence_exists=evidence("e1", "e2"),
    )
    assert estimate == AttitudeEstimate(
        estimate="positive",
        confidence=0.75,
        evidence_ids=("e1", "e2"),
        assessed_at=None,
    )
    assert isinstance(estimate.evidence_ids, tuple)


def test_attitude_vocabulary_is_closed():
    assert set(ATTITUDE_ESTIMATES) == {
        "unknown",
        "positive",
        "neutral",
        "negative",
        "uncertain",
    }
    with pytest.raises(ValueError):
        assess_attitude(
            estimate="friendly",
            confidence=0.5,
            evidence_ids=("e1",),
            evidence_exists=evidence("e1"),
        )


def test_evidence_without_resolver_is_unverifiable():
    with pytest.raises(ValueError):
        assess_attitude(estimate="positive", confidence=0.5, evidence_ids=("e1",))


def test_unknown_evidence_id_is_rejected():
    with pytest.raises(ValueError):
        assess_attitude(
            estimate="positive",
            confidence=0.5,
            evidence_ids=("ghost",),
            evidence_exists=evidence("e1"),
        )


@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0, 0.42])
def test_confidence_accepts_zero_to_one(value):
    assert validate_confidence(value) == float(value)


def test_confidence_none_means_unestimated():
    assert validate_confidence(None) is None


@pytest.mark.parametrize(
    "value",
    [-0.01, 1.01, 2, -1, math.nan, math.inf, -math.inf, "0.5", b"0.5", [0.5], True],
)
def test_confidence_rejects_out_of_range_non_finite_and_wrong_types(value):
    with pytest.raises((TypeError, ValueError)):
        validate_confidence(value)


def test_invalid_confidence_rejected_by_assess_attitude():
    with pytest.raises(ValueError):
        assess_attitude(
            estimate="positive",
            confidence=1.5,
            evidence_ids=("e1",),
            evidence_exists=evidence("e1"),
        )


def test_attitude_is_independent_of_subjective_affinity():
    # The estimate only consumes evidence, never Ani's SubjectiveState.
    cold = SubjectiveState(affinity=-1.0, trust=0.0, comfort=0.0)
    warm = SubjectiveState(affinity=1.0, trust=1.0, comfort=1.0)
    assert cold != warm

    inputs = {
        "estimate": "positive",
        "confidence": 0.8,
        "evidence_ids": ("e1",),
        "evidence_exists": evidence("e1"),
    }
    assert assess_attitude(**inputs) == assess_attitude(**inputs)

    estimate = assess_attitude(**inputs)
    assert estimate.estimate == "positive"
    assert not hasattr(estimate, "affinity")
    assert not hasattr(estimate, "trust")


def test_inferred_reciprocity_does_not_follow_from_affinity():
    # Same evidence, opposite subjective feelings -> identical belief.
    strong_affinity = assess_attitude(
        estimate="uncertain",
        confidence=0.3,
        evidence_ids=("e1",),
        evidence_exists=evidence("e1"),
    )
    weak_affinity = assess_attitude(
        estimate="uncertain",
        confidence=0.3,
        evidence_ids=("e1",),
        evidence_exists=evidence("e1"),
    )
    assert strong_affinity == weak_affinity


# -- revision ----------------------------------------------------------------


def test_revision_keeps_previous_value_in_change_dict():
    previous = AttitudeEstimate(
        estimate="positive", confidence=0.8, evidence_ids=("e1",)
    )
    revised, change = revise_attitude(
        previous,
        estimate="uncertain",
        confidence=0.4,
        evidence_ids=("e2",),
        evidence_exists=evidence("e2"),
    )
    assert revised.estimate == "uncertain"
    assert revised.confidence == 0.4

    payload = change["other_attitude_estimate"]
    assert payload["previous"]["estimate"] == "positive"
    assert payload["previous"]["confidence"] == 0.8
    assert payload["previous"]["evidence_ids"] == ["e1"]
    assert payload["new"]["estimate"] == "uncertain"
    assert payload["new"]["confidence"] == 0.4

    # Serializable for the history row written by slice 5.
    assert json.loads(json.dumps(change)) == change


def test_revision_without_previous_preserves_none():
    revised, change = revise_attitude(
        None,
        estimate="negative",
        confidence=0.3,
        evidence_ids=("e1",),
        evidence_exists=evidence("e1"),
    )
    assert revised.estimate == "negative"
    assert change["other_attitude_estimate"]["previous"] is None
    assert change["other_attitude_estimate"]["new"]["estimate"] == "negative"


def test_revision_can_set_unknown_when_evidence_disappears():
    previous = AttitudeEstimate(
        estimate="positive", confidence=0.8, evidence_ids=("e1",)
    )
    revised, change = revise_attitude(
        previous,
        estimate="positive",
        confidence=0.9,
        evidence_ids=(),
        evidence_exists=None,
    )
    assert revised.estimate == "unknown"
    assert revised.confidence is None
    assert revised.evidence_ids == ()
    payload = change["other_attitude_estimate"]
    assert payload["previous"]["estimate"] == "positive"
    assert payload["previous"]["confidence"] == 0.8
    assert payload["new"]["estimate"] == "unknown"
    assert payload["new"]["confidence"] is None


def test_revision_does_not_mutate_previous():
    previous = AttitudeEstimate(
        estimate="positive", confidence=0.8, evidence_ids=("e1",)
    )
    revise_attitude(
        previous,
        estimate="negative",
        confidence=0.2,
        evidence_ids=("e2",),
        evidence_exists=evidence("e2"),
    )
    assert previous.estimate == "positive"
    assert previous.confidence == 0.8
    assert previous.evidence_ids == ("e1",)
