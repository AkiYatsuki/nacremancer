"""Dormancy and session-boundary cadence (RELATIONSHIP.md §6, §8.2).

Pure domain helpers plus one small config object; nothing here touches the
store, the clock, or the network. The facade decides when a boundary happens
and persists the result.

Two rules from §6 drive the design:

* the inactivity threshold is configuration, not a universal constant, so a
  conservative default is offered but always overridable (§6 rule 2);
* inactivity can only ever produce ``dormant``. There is no path from
  inactivity to ``ended`` (§6 rule 1), and the subjective dimensions are never
  decayed because time passed (§6, final paragraph).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

from nacremancer.relationship.models import RelationshipAssessment, RelationshipRecord
from nacremancer.relationship.registry import dormancy_target, validate_transition

# Conservative default: 30 days. Callers must be able to override this; it is
# not a claim that 30 days fits every relationship type or deployment.
DEFAULT_DORMANT_AFTER_SECONDS: float = 30 * 24 * 60 * 60

# History source for rows written by the session-boundary cadence hook (§9).
SESSION_BOUNDARY_SOURCE = "session_boundary"

__all__ = [
    "DEFAULT_DORMANT_AFTER_SECONDS",
    "SESSION_BOUNDARY_SOURCE",
    "DormancyConfig",
    "boundary_changes",
    "dormancy_candidates",
    "last_meaningful_activity",
    "wake_candidates",
]


@dataclass(frozen=True)
class DormancyConfig:
    """How long a type may go without meaningful activity before dormancy.

    ``dormant_after_seconds`` must be a positive, finite number of seconds.
    The default is conservative and explicitly meant to be overridden per
    deployment or per call (§6 rule 2).
    """

    dormant_after_seconds: float = DEFAULT_DORMANT_AFTER_SECONDS

    def __post_init__(self) -> None:
        value = self.dormant_after_seconds
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                "dormant_after_seconds must be a number of seconds, "
                f"got {type(value).__name__}"
            )
        seconds = float(value)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(
                f"dormant_after_seconds must be positive and finite, got {value!r}"
            )
        object.__setattr__(self, "dormant_after_seconds", seconds)


# -- timestamp handling -----------------------------------------------------


def _parse_timestamp(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp (or datetime) as aware UTC; else ``None``.

    Naive values are treated as UTC so comparisons never mix offsets. Invalid
    or missing values are ignored rather than guessed, matching §8.4's rule
    that the domain never invents missing data.
    """
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None

    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _require_moment(value: object, name: str) -> datetime:
    moment = _parse_timestamp(value)
    if moment is None:
        raise ValueError(f"{name} must be a datetime or ISO-8601 timestamp")
    return moment


def last_meaningful_activity(record: RelationshipRecord) -> datetime:
    """The latest timestamp that shows the record was touched (§8.2).

    Takes the maximum of every assessment's ``assessed_at``, every history
    row's ``changed_at``, and ``record.created_at``. ``None`` and unparseable
    entries are skipped; a record with nothing parseable raises ``ValueError``
    instead of pretending it is stale or fresh.
    """
    timestamps: list[object] = [record.created_at]
    timestamps.extend(assessment.assessed_at for assessment in record.assessments)
    timestamps.extend(change.changed_at for change in record.history)

    parsed = [
        moment
        for moment in (_parse_timestamp(value) for value in timestamps)
        if moment is not None
    ]
    if not parsed:
        raise ValueError(f"record {record.id!r} has no parseable activity timestamps")
    return max(parsed)


def _assessment_activity(
    record: RelationshipRecord,
    assessment: RelationshipAssessment,
) -> datetime | None:
    """Activity time for one type: its ``assessed_at``, else the record's.

    Falling back to :func:`last_meaningful_activity` keeps an assessment with
    no timestamp from being treated as arbitrarily old.
    """
    moment = _parse_timestamp(assessment.assessed_at)
    if moment is not None:
        return moment
    try:
        return last_meaningful_activity(record)
    except ValueError:
        return None


# -- candidate selection ----------------------------------------------------


def dormancy_candidates(
    record: RelationshipRecord,
    *,
    now: datetime,
    config: DormancyConfig | None = None,
) -> tuple[RelationshipAssessment, ...]:
    """Active assessments whose last activity is older than the threshold.

    Only ``active`` is ever returned. ``candidate``, ``dormant``, and
    ``ended`` are deliberately excluded: formation-in-progress is not
    staleness, an already dormant type needs no second transition, and an
    ended type must stay ended (§6 rules 1 and 4).
    """
    current = _require_moment(now, "now")
    active_config = config or DormancyConfig()
    threshold = timedelta(seconds=active_config.dormant_after_seconds)

    candidates: list[RelationshipAssessment] = []
    for assessment in record.assessments:
        if assessment.status != "active":
            continue
        activity = _assessment_activity(record, assessment)
        if activity is None:
            continue
        if current - activity > threshold:
            candidates.append(assessment)
    return tuple(candidates)


def wake_candidates(
    record: RelationshipRecord,
) -> tuple[RelationshipAssessment, ...]:
    """Assessments that resumed interaction may return to ``active`` (§6.3)."""
    return tuple(
        assessment
        for assessment in record.assessments
        if assessment.status == "dormant"
    )


# -- boundary plan ----------------------------------------------------------


def _change_fragment(
    previous: RelationshipAssessment,
    new: RelationshipAssessment,
) -> dict:
    """Compact history fragment: only the status moved (§9, §8.3)."""
    return {
        "status": {
            "previous": previous.status,
            "new": new.status,
        }
    }


def boundary_changes(
    record: RelationshipRecord,
    *,
    now: datetime,
    config: DormancyConfig | None = None,
    interacted: bool,
) -> list[tuple[RelationshipAssessment, RelationshipAssessment, dict]]:
    """Plan the status-only updates for one session boundary (§8.2).

    Returns ``(previous, new, change_fragment)`` triples and performs no I/O.

    * ``interacted=True`` resumes meaningful interaction, so every dormant
      assessment returns to ``active``. The dimension fields are copied
      verbatim and ``assessed_at`` is refreshed to the boundary time, which
      is what makes a repeated call a no-op.
    * ``interacted=False`` moves stale active assessments to ``dormant`` via
      :func:`registry.dormancy_target`; it can never produce ``ended``.
    * Anything else (fresh active, candidate, ended, already dormant under
      inactivity) yields no entry, so callers write no history for a no-op.
    """
    current = _require_moment(now, "now")
    now_iso = current.isoformat()
    pairs: list[tuple[RelationshipAssessment, RelationshipAssessment, dict]] = []

    if interacted:
        for previous in wake_candidates(record):
            validate_transition(previous.status, "active")
            new = replace(previous, status="active", assessed_at=now_iso)
            pairs.append((previous, new, _change_fragment(previous, new)))
        return pairs

    for previous in dormancy_candidates(record, now=current, config=config):
        target = dormancy_target(previous.status)
        if target is None:
            continue
        validate_transition(previous.status, target)
        new = replace(previous, status=target)
        pairs.append((previous, new, _change_fragment(previous, new)))
    return pairs
