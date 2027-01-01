"""Relationship type registry, formation policy, and lifecycle validation.

Pure domain logic (RELATIONSHIP.md §2.2, §5, §5.1, §6, §8.4): no I/O and no
dependency on the store. A type is declared once here and looked up by id;
the model may not invent type ids or executable formation rules at runtime.

Lifecycle is validated per assessment, so coexisting types (for example a
dormant friendship and an active collaboration) do not affect each other.
Inactivity can only ever produce ``dormant``; ``ended`` requires an explicit
ending event or sufficiently strong termination evidence (§6 rule 1).
"""

from dataclasses import dataclass

FORMATION_POLICIES = ("behavioral_inference", "mutual_explicit_confirmation")

BEHAVIORAL_INFERENCE = "behavioral_inference"
MUTUAL_EXPLICIT_CONFIRMATION = "mutual_explicit_confirmation"

# Per-assessment lifecycle (§6). ``ended`` is terminal and may only follow an
# explicit ending event, never inactivity alone.
ALLOWED_TRANSITIONS = {
    "candidate": {"active", "ended"},
    "active": {"dormant", "ended"},
    "dormant": {"active", "ended"},
    "ended": set(),
}

# Inactivity is only ever expressible as dormancy. There is deliberately no
# ``active -> ended`` entry here.
DORMANCY_TRANSITIONS = {"active": "dormant"}

__all__ = [
    "ALLOWED_TRANSITIONS",
    "BEHAVIORAL_INFERENCE",
    "BUILTIN_TYPES",
    "DORMANCY_TRANSITIONS",
    "FORMATION_POLICIES",
    "MUTUAL_EXPLICIT_CONFIRMATION",
    "REGISTRY",
    "InvalidTransition",
    "TypeDefinition",
    "UnknownRelationshipType",
    "can_activate",
    "can_transition",
    "dormancy_target",
    "get_type",
    "register",
    "validate_transition",
]


class UnknownRelationshipType(ValueError):
    """Raised when a type id is not present in the registry (§8.4)."""


class InvalidTransition(ValueError):
    """Raised when a lifecycle transition is not permitted (§6)."""


@dataclass(frozen=True)
class TypeDefinition:
    """One declarative relationship type (§5)."""

    id: str
    label: str
    formation_policy: str
    requires_mutual_explicit_confirmation: bool


BUILTIN_TYPES = (
    TypeDefinition(
        id="friend",
        label="Friend",
        formation_policy=BEHAVIORAL_INFERENCE,
        requires_mutual_explicit_confirmation=False,
    ),
    TypeDefinition(
        id="romantic_partner",
        label="Romantic partner",
        formation_policy=MUTUAL_EXPLICIT_CONFIRMATION,
        requires_mutual_explicit_confirmation=True,
    ),
    TypeDefinition(
        id="spouse",
        label="Spouse",
        formation_policy=MUTUAL_EXPLICIT_CONFIRMATION,
        requires_mutual_explicit_confirmation=True,
    ),
)

REGISTRY: dict[str, TypeDefinition] = {
    type_def.id: type_def for type_def in BUILTIN_TYPES
}


def get_type(type_id: str) -> TypeDefinition:
    """Resolve a registered type by id (§5, §8.4).

    Read-only: lookups never mutate the registry. Unknown ids raise
    ``UnknownRelationshipType`` rather than fabricating a definition.
    """
    try:
        return REGISTRY[type_id]
    except KeyError:
        raise UnknownRelationshipType(
            f"unknown relationship type {type_id!r}; "
            f"registered types are {sorted(REGISTRY)}"
        ) from None


def register(type_def: TypeDefinition) -> TypeDefinition:
    """Deliberately add a type definition to the registry (§5).

    Extension is a configuration/code change, never a runtime model action.
    Rejects duplicate ids, empty ids/labels, unknown formation policies, and
    a flag that contradicts the chosen policy.
    """
    if not isinstance(type_def, TypeDefinition):
        raise TypeError("type_def must be a TypeDefinition")

    if not isinstance(type_def.id, str) or not type_def.id.strip():
        raise ValueError("relationship type id must be non-empty")
    if not isinstance(type_def.label, str) or not type_def.label.strip():
        raise ValueError(
            f"relationship type {type_def.id!r} must have a non-empty label"
        )
    if type_def.formation_policy not in FORMATION_POLICIES:
        raise ValueError(
            f"unknown formation policy {type_def.formation_policy!r}; "
            f"expected one of {FORMATION_POLICIES}"
        )

    expected_mutual = type_def.formation_policy == MUTUAL_EXPLICIT_CONFIRMATION
    if type_def.requires_mutual_explicit_confirmation is not expected_mutual:
        raise ValueError(
            f"relationship type {type_def.id!r} has inconsistent "
            f"requires_mutual_explicit_confirmation="
            f"{type_def.requires_mutual_explicit_confirmation!r} for policy "
            f"{type_def.formation_policy!r}"
        )

    if type_def.id in REGISTRY:
        raise ValueError(f"relationship type {type_def.id!r} is already registered")

    REGISTRY[type_def.id] = type_def
    return type_def


def can_transition(from_status: str, to_status: str) -> bool:
    """Whether one lifecycle step is permitted (§6). Unknown states are False."""
    return to_status in ALLOWED_TRANSITIONS.get(from_status, set())


def validate_transition(from_status: str, to_status: str) -> None:
    """Raise ``InvalidTransition`` unless the step is permitted (§6, §8.4)."""
    if not can_transition(from_status, to_status):
        raise InvalidTransition(
            f"cannot transition relationship assessment from "
            f"{from_status!r} to {to_status!r}"
        )


def dormancy_target(from_status: str) -> str | None:
    """The status inactivity may produce for ``from_status``, or ``None``.

    Only ``active`` can become dormant; inactivity never returns ``ended``.
    """
    return DORMANCY_TRANSITIONS.get(from_status)


def can_activate(
    type_def: TypeDefinition,
    *,
    basis: str,
    mutual_confirmation_satisfied: bool = False,
) -> bool:
    """Whether an assessment may move from candidate to active (§5, §5.1).

    Behavioral inference is satisfied by behavioral evidence, with no
    message-count rule. Mutual confirmation requires the explicit flag; the
    evidence is never enough on its own. Anything unknown or insufficient is
    conservatively ``False`` so the caller keeps the assessment as candidate.
    """
    if type_def.formation_policy == BEHAVIORAL_INFERENCE:
        return basis == BEHAVIORAL_INFERENCE
    if type_def.formation_policy == MUTUAL_EXPLICIT_CONFIRMATION:
        return mutual_confirmation_satisfied is True
    return False
