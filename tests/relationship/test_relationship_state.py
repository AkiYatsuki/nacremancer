"""Acceptance tests for issue #26: subjective state (unknown is not neutral).

Covers RELATIONSHIP.md §3, §3.1, and §8.3/§8.4: ranges per dimension, ``None``
as unknown, and partial updates that never coerce unknown to zero.
"""

import math

import pytest

from nacremancer.relationship.models import SubjectiveState
from nacremancer.relationship.state import (
    DIMENSION_RANGES,
    DIMENSIONS,
    apply_updates,
    is_known,
    validate_dimension,
)

# -- vocabulary --------------------------------------------------------------


def test_dimensions_and_ranges_match_spec():
    assert DIMENSIONS == ("familiarity", "affinity", "trust", "comfort")
    assert DIMENSION_RANGES == {
        "familiarity": (0.0, 1.0),
        "affinity": (-1.0, 1.0),
        "trust": (0.0, 1.0),
        "comfort": (0.0, 1.0),
    }


# -- unknown vs known --------------------------------------------------------


def test_all_none_state_round_trips_as_unknown():
    state = SubjectiveState()
    result = apply_updates(state, {})
    assert result == state
    for dimension in DIMENSIONS:
        assert not is_known(result, dimension)
        assert getattr(result, dimension) is None


def test_zero_is_known_and_distinct_from_none():
    state = apply_updates(
        SubjectiveState(), {"familiarity": 0.0, "trust": 0.0, "comfort": 0.0}
    )
    assert state.familiarity == 0.0
    assert is_known(state, "familiarity")
    assert validate_dimension("familiarity", 0.0) == 0.0
    assert validate_dimension("familiarity", 0.0) is not None
    assert validate_dimension("comfort", None) is None
    # affinity stays unknown, not neutral-zero
    assert state.affinity is None
    assert not is_known(state, "affinity")


# -- per-dimension bounds ----------------------------------------------------


@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0])
def test_affinity_accepts_full_range(value):
    assert validate_dimension("affinity", value) == value


@pytest.mark.parametrize("dimension", ["familiarity", "trust", "comfort"])
@pytest.mark.parametrize("value", [-1.0, -0.1])
def test_bounded_dimensions_reject_negative(dimension, value):
    with pytest.raises(ValueError):
        validate_dimension(dimension, value)


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("value", [1.1, 2.0, 1e9])
def test_all_dimensions_reject_above_one(dimension, value):
    with pytest.raises(ValueError):
        validate_dimension(dimension, value)


def test_affinity_rejects_below_minus_one():
    with pytest.raises(ValueError):
        validate_dimension("affinity", -1.1)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_boundaries_are_inclusive(dimension):
    low, high = DIMENSION_RANGES[dimension]
    assert validate_dimension(dimension, low) == low
    assert validate_dimension(dimension, high) == high


# -- invalid values and names ------------------------------------------------


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_rejects_non_finite(dimension, value):
    with pytest.raises(ValueError):
        validate_dimension(dimension, value)


@pytest.mark.parametrize("value", ["0.5", "", b"0.5", [0.5], True, False])
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_rejects_wrong_types(dimension, value):
    with pytest.raises((TypeError, ValueError)):
        validate_dimension(dimension, value)


@pytest.mark.parametrize("name", ["intimacy", "", "Trust", "familiarity "])
def test_rejects_unknown_dimension_names(name):
    with pytest.raises(ValueError):
        validate_dimension(name, 0.5)
    with pytest.raises(ValueError):
        is_known(SubjectiveState(), name)
    with pytest.raises(ValueError):
        apply_updates(SubjectiveState(), {name: 0.5})


# -- partial updates ---------------------------------------------------------


def test_partial_update_changes_only_supplied_keys():
    before = SubjectiveState(familiarity=0.4, affinity=None, trust=0.6, comfort=None)
    after = apply_updates(before, {"trust": 0.9})
    assert after == SubjectiveState(
        familiarity=0.4, affinity=None, trust=0.9, comfort=None
    )
    assert after.affinity is None
    assert after.comfort is None
    # original is untouched
    assert before.trust == 0.6


def test_prior_unknown_dimensions_stay_unknown():
    before = SubjectiveState()
    after = apply_updates(before, {"familiarity": 0.3})
    assert after.familiarity == 0.3
    for dimension in ("affinity", "trust", "comfort"):
        assert getattr(after, dimension) is None


def test_update_can_mark_unknown_again():
    before = SubjectiveState(affinity=0.7)
    after = apply_updates(before, {"affinity": None})
    assert after.affinity is None
    assert not is_known(after, "affinity")


def test_empty_updates_return_equal_state():
    before = SubjectiveState(familiarity=0.1, affinity=-0.2)
    after = apply_updates(before, {})
    assert after == before
    assert after is not before


def test_invalid_update_raises_and_leaves_original_unchanged():
    before = SubjectiveState(familiarity=0.25, trust=0.5)
    updates = {"familiarity": 0.8, "trust": 1.5}
    with pytest.raises(ValueError):
        apply_updates(before, updates)
    assert before == SubjectiveState(familiarity=0.25, trust=0.5)
    # caller's mapping is not mutated either
    assert updates == {"familiarity": 0.8, "trust": 1.5}


def test_invalid_value_prevents_partial_commit():
    before = SubjectiveState()
    with pytest.raises(ValueError):
        apply_updates(before, {"trust": 0.4, "comfort": math.nan})
    assert before == SubjectiveState()


def test_non_dict_updates_rejected():
    with pytest.raises((TypeError, ValueError)):
        apply_updates(SubjectiveState(), [("trust", 0.5)])  # type: ignore[arg-type]


def test_affinity_can_go_negative_and_back_to_zero():
    state = SubjectiveState()
    state = apply_updates(state, {"affinity": -0.8})
    assert state.affinity == -0.8
    state = apply_updates(state, {"affinity": -0.2})
    assert state.affinity == -0.2
    state = apply_updates(state, {"affinity": 0.0})
    assert state.affinity == 0.0
    assert is_known(state, "affinity")


def test_apply_updates_never_mutates_state():
    before = SubjectiveState(familiarity=0.5)
    after = apply_updates(before, {"familiarity": 0.9})
    assert before.familiarity == 0.5
    assert after.familiarity == 0.9
