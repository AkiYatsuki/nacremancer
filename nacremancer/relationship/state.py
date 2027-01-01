"""Validation and partial updates for subjective state (RELATIONSHIP.md §3, §8.3).

Pure functions, no I/O. ``None`` means "unknown", never "neutral" (§3.1): a
known ``0.0`` stays ``0.0`` and is distinct from an unestimated dimension.
Validation is complete before any new state is built, so a rejected update
leaves both the caller's mapping and the original state untouched (§8.4).
"""

import math
from collections.abc import Mapping

from nacremancer.relationship.models import SubjectiveState

DIMENSIONS = ("familiarity", "affinity", "trust", "comfort")

DIMENSION_RANGES: dict[str, tuple[float, float]] = {
    "familiarity": (0.0, 1.0),
    "affinity": (-1.0, 1.0),
    "trust": (0.0, 1.0),
    "comfort": (0.0, 1.0),
}

__all__ = [
    "DIMENSIONS",
    "DIMENSION_RANGES",
    "apply_updates",
    "is_known",
    "validate_dimension",
]


def validate_dimension(name: str, value: float | None) -> float | None:
    """Return ``value`` as a float, or ``None`` for an unknown dimension.

    Raises ``ValueError`` for an unknown dimension name, a non-numeric or
    non-finite value (``NaN``/``inf``), or a value outside the dimension's
    configured range. ``0.0`` is a valid known value on every dimension.
    """
    if name not in DIMENSION_RANGES:
        raise ValueError(
            f"unknown subjective dimension {name!r}; expected one of {DIMENSIONS}"
        )
    if value is None:
        return None
    # ``bool`` is an ``int`` subclass; it is never a meaningful estimate.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number or None, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    low, high = DIMENSION_RANGES[name]
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")
    return number


def is_known(state: SubjectiveState, dimension: str) -> bool:
    """Whether the dimension has an estimate, as opposed to ``None`` (unknown)."""
    if dimension not in DIMENSION_RANGES:
        raise ValueError(
            f"unknown subjective dimension {dimension!r}; expected one of {DIMENSIONS}"
        )
    return getattr(state, dimension) is not None


def apply_updates(
    state: SubjectiveState, updates: Mapping[str, float | None]
) -> SubjectiveState:
    """Apply a partial update, returning a new state without mutating ``state``.

    Only supplied dimensions change; omitted dimensions keep their prior value,
    including ``None``. Every key and value is validated before anything is
    constructed, so invalid input raises ``ValueError`` and changes nothing.
    """
    if not isinstance(updates, Mapping):
        raise TypeError(
            f"updates must be a mapping of dimension -> value, "
            f"got {type(updates).__name__}"
        )

    validated: dict[str, float | None] = {}
    for name, value in updates.items():
        if name not in DIMENSION_RANGES:
            raise ValueError(
                f"unknown subjective dimension {name!r}; expected one of {DIMENSIONS}"
            )
        validated[name] = validate_dimension(name, value)

    merged = {dimension: getattr(state, dimension) for dimension in DIMENSIONS}
    merged.update(validated)
    return SubjectiveState(**merged)
