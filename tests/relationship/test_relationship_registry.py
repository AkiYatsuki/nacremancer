"""Acceptance tests for issue #27: type registry, formation policy, lifecycle.

Pure domain checks: no store, no I/O. Lifecycle independence is exercised on
separate ``RelationshipAssessment`` values, exactly as concurrent types are
represented in the model.
"""

from dataclasses import FrozenInstanceError, replace

import pytest

from nacremancer.relationship.models import ASSESSMENT_STATUSES, RelationshipAssessment
from nacremancer.relationship.registry import (
    ALLOWED_TRANSITIONS,
    BUILTIN_TYPES,
    DORMANCY_TRANSITIONS,
    FORMATION_POLICIES,
    REGISTRY,
    InvalidTransition,
    TypeDefinition,
    UnknownRelationshipType,
    can_activate,
    can_transition,
    dormancy_target,
    get_type,
    register,
    validate_transition,
)


@pytest.fixture(autouse=True)
def _isolated_registry():
    """Keep deliberate ``register`` calls from leaking between tests."""
    snapshot = dict(REGISTRY)
    try:
        yield
    finally:
        REGISTRY.clear()
        REGISTRY.update(snapshot)


def _assessment(type_id: str, status: str = "candidate") -> RelationshipAssessment:
    return RelationshipAssessment(
        type_id=type_id,
        status=status,
        basis="behavioral_inference",
    )


# -- registry and built-ins (§2.2, §5) --------------------------------------


def test_builtin_types_resolve_with_their_policies_and_flags():
    friend = get_type("friend")
    assert isinstance(friend, TypeDefinition)
    assert friend.label == "Friend"
    assert friend.formation_policy == "behavioral_inference"
    assert friend.requires_mutual_explicit_confirmation is False

    romantic = get_type("romantic_partner")
    assert romantic.label == "Romantic partner"
    assert romantic.formation_policy == "mutual_explicit_confirmation"
    assert romantic.requires_mutual_explicit_confirmation is True

    spouse = get_type("spouse")
    assert spouse.label == "Spouse"
    assert spouse.formation_policy == "mutual_explicit_confirmation"
    assert spouse.requires_mutual_explicit_confirmation is True

    assert FORMATION_POLICIES == (
        "behavioral_inference",
        "mutual_explicit_confirmation",
    )
    for type_def in BUILTIN_TYPES:
        assert REGISTRY[type_def.id] is type_def


def test_builtin_types_are_independent_definitions():
    friend = get_type("friend")
    romantic = get_type("romantic_partner")
    spouse = get_type("spouse")

    assert {friend.id, romantic.id, spouse.id} == {
        "friend",
        "romantic_partner",
        "spouse",
    }
    assert friend is not romantic and romantic is not spouse
    assert friend.formation_policy != romantic.formation_policy
    assert romantic.requires_mutual_explicit_confirmation is True
    assert friend.requires_mutual_explicit_confirmation is False


def test_type_definition_is_frozen():
    type_def = get_type("friend")
    with pytest.raises(FrozenInstanceError):
        type_def.label = "Best friend"  # type: ignore[misc]


def test_unknown_type_id_raises_unknown_relationship_type():
    with pytest.raises(UnknownRelationshipType):
        get_type("enemy")
    # The registry error is a ValueError per the domain envelope (§8.4).
    with pytest.raises(ValueError):
        get_type("enemy")


def test_lookups_do_not_mutate_registry():
    before = dict(REGISTRY)
    get_type("friend")
    get_type("romantic_partner")
    assert REGISTRY == before


def test_register_rejects_duplicate_id():
    duplicate = TypeDefinition(
        id="friend",
        label="Friend again",
        formation_policy="behavioral_inference",
        requires_mutual_explicit_confirmation=False,
    )
    before = dict(REGISTRY)
    with pytest.raises(ValueError):
        register(duplicate)
    assert REGISTRY == before


@pytest.mark.parametrize(
    "type_def",
    [
        TypeDefinition("", "Empty id", "behavioral_inference", False),
        TypeDefinition("   ", "Blank id", "behavioral_inference", False),
        TypeDefinition("no_label", "", "behavioral_inference", False),
        TypeDefinition("blank_label", "   ", "behavioral_inference", False),
        TypeDefinition("unknown_policy", "X", "made_up_policy", False),
        TypeDefinition(
            "mutual_without_flag", "X", "mutual_explicit_confirmation", False
        ),
        TypeDefinition("behavioral_with_flag", "X", "behavioral_inference", True),
    ],
)
def test_register_rejects_invalid_definitions(type_def):
    before = dict(REGISTRY)
    with pytest.raises(ValueError):
        register(type_def)
    assert REGISTRY == before


def test_registering_one_type_does_not_affect_others():
    friend_before = get_type("friend")
    romantic_before = get_type("romantic_partner")

    collaborator = TypeDefinition(
        id="collaborator",
        label="Collaborator",
        formation_policy="behavioral_inference",
        requires_mutual_explicit_confirmation=False,
    )
    register(collaborator)

    assert get_type("collaborator") == collaborator
    assert get_type("friend") is friend_before
    assert get_type("romantic_partner") is romantic_before
    assert get_type("romantic_partner").requires_mutual_explicit_confirmation is True


def test_register_returns_the_registered_definition():
    collaborator = TypeDefinition(
        id="collaborator",
        label="Collaborator",
        formation_policy="behavioral_inference",
        requires_mutual_explicit_confirmation=False,
    )
    assert register(collaborator) is collaborator
    with pytest.raises(ValueError):
        register(collaborator)


# -- formation policy (§5.1) ------------------------------------------------


def test_friend_activates_from_behavioral_evidence():
    friend = get_type("friend")
    assert can_activate(friend, basis="behavioral_inference") is True
    # There is no message-count rule; the basis alone is the policy input.
    assert can_activate(friend, basis="mutual_explicit_confirmation") is False


@pytest.mark.parametrize("type_id", ["romantic_partner", "spouse"])
def test_mutual_types_do_not_activate_from_behavioral_evidence(type_id):
    type_def = get_type(type_id)
    assessment = _assessment(type_id, status="candidate")

    assert (
        can_activate(
            type_def,
            basis="behavioral_inference",
            mutual_confirmation_satisfied=False,
        )
        is False
    )
    # The caller keeps the assessment as candidate when activation fails.
    assert assessment.status == "candidate"


def test_romantic_partner_activates_only_with_mutual_confirmation():
    romantic = get_type("romantic_partner")

    assert (
        can_activate(
            romantic,
            basis="behavioral_inference",
            mutual_confirmation_satisfied=True,
        )
        is True
    )
    assert (
        can_activate(
            romantic,
            basis="mutual_explicit_confirmation",
            mutual_confirmation_satisfied=False,
        )
        is False
    )
    # The flag alone is required: behavioral evidence never substitutes.
    assert can_activate(romantic, basis="behavioral_inference") is False


def test_can_activate_is_conservative_for_unknown_policy():
    rogue = TypeDefinition(
        id="rogue",
        label="Rogue",
        formation_policy="made_up_policy",
        requires_mutual_explicit_confirmation=False,
    )
    assert can_activate(rogue, basis="behavioral_inference") is False
    assert (
        can_activate(
            rogue,
            basis="mutual_explicit_confirmation",
            mutual_confirmation_satisfied=True,
        )
        is False
    )


# -- lifecycle (§6) ---------------------------------------------------------


@pytest.mark.parametrize(
    ("from_status", "to_status"),
    [
        ("candidate", "active"),
        ("candidate", "ended"),
        ("active", "dormant"),
        ("active", "ended"),
        ("dormant", "active"),
        ("dormant", "ended"),
    ],
)
def test_allowed_transitions_pass(from_status, to_status):
    assert can_transition(from_status, to_status) is True
    validate_transition(from_status, to_status)


@pytest.mark.parametrize(
    ("from_status", "to_status"),
    [
        ("candidate", "dormant"),
        ("candidate", "candidate"),
        ("active", "candidate"),
        ("active", "active"),
        ("dormant", "candidate"),
        ("dormant", "dormant"),
        ("unknown", "active"),
        ("candidate", "unknown"),
        ("ended", "active"),
        ("ended", "dormant"),
        ("ended", "candidate"),
        ("ended", "ended"),
    ],
)
def test_invalid_transitions_raise(from_status, to_status):
    assert can_transition(from_status, to_status) is False
    with pytest.raises(InvalidTransition):
        validate_transition(from_status, to_status)
    assert issubclass(InvalidTransition, ValueError)


def test_ended_is_terminal():
    assert ALLOWED_TRANSITIONS["ended"] == set()
    for target in ASSESSMENT_STATUSES:
        assert can_transition("ended", target) is False
        with pytest.raises(InvalidTransition):
            validate_transition("ended", target)


def test_inactivity_only_produces_dormancy_never_ended():
    assert DORMANCY_TRANSITIONS == {"active": "dormant"}
    assert "ended" not in DORMANCY_TRANSITIONS.values()
    assert dormancy_target("active") == "dormant"
    assert dormancy_target("candidate") is None
    assert dormancy_target("dormant") is None
    assert dormancy_target("ended") is None


# -- multiple types coexist independently (§2.2, §6) ------------------------


def test_three_types_hold_independent_statuses_for_one_target():
    register(
        TypeDefinition(
            id="collaborator",
            label="Collaborator",
            formation_policy="behavioral_inference",
            requires_mutual_explicit_confirmation=False,
        )
    )

    assessments = {
        "friend": _assessment("friend", status="active"),
        "romantic_partner": _assessment("romantic_partner", status="candidate"),
        "collaborator": _assessment("collaborator", status="active"),
    }

    # A friendship can go dormant while the collaboration stays active and the
    # romantic assessment stays candidate.
    validate_transition(assessments["friend"].status, "dormant")
    assessments["friend"] = replace(assessments["friend"], status="dormant")

    assert assessments["friend"].status == "dormant"
    assert assessments["collaborator"].status == "active"
    assert assessments["romantic_partner"].status == "candidate"

    # Romance activates independently once mutual confirmation exists, without
    # touching the other two assessments.
    romantic = get_type("romantic_partner")
    assert (
        can_activate(
            romantic,
            basis="mutual_explicit_confirmation",
            mutual_confirmation_satisfied=True,
        )
        is True
    )
    validate_transition(assessments["romantic_partner"].status, "active")
    assessments["romantic_partner"] = replace(
        assessments["romantic_partner"], status="active"
    )

    assert assessments["romantic_partner"].status == "active"
    assert assessments["friend"].status == "dormant"
    assert assessments["collaborator"].status == "active"
