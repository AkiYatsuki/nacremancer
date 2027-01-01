"""Forgetting: time decay, value competition, dormancy and Evidence Archive.

v0.1 never performs irreversible automatic deletion. Active ordinary memories
whose decayed value falls below the dormancy threshold move to ``dormant``;
their raw rows, evidence and history stay intact. Core Memories are skipped.
Dormant memories can be reactivated later (explicitly, or when new evidence or
access activity is observed). Evidence needed for later reinterpretation is
kept in the Evidence Archive and is only read on demand, never injected into
daily recall.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

DEFAULT_DECAY_HALF_LIFE_DAYS = 30.0
DEFAULT_DORMANT_THRESHOLD = 0.15
DEFAULT_REACTIVATION_IMPORTANCE = 2.0
DEFAULT_REACTIVATION_SCORE = 0.45


@dataclass(frozen=True)
class ForgettingPolicy:
    """Configurable conservative defaults (prototype §7 Phase 7, §16)."""

    half_life_days: float = DEFAULT_DECAY_HALF_LIFE_DAYS
    dormant_threshold: float = DEFAULT_DORMANT_THRESHOLD
    reactivation_importance: float = DEFAULT_REACTIVATION_IMPORTANCE
    reactivation_score: float = DEFAULT_REACTIVATION_SCORE

    def as_dict(self) -> dict[str, Any]:
        return {
            "half_life_days": self.half_life_days,
            "dormant_threshold": self.dormant_threshold,
            "reactivation_importance": self.reactivation_importance,
            "reactivation_score": self.reactivation_score,
        }


@dataclass(frozen=True)
class ForgettingReport:
    dormant_ids: tuple[str, ...] = ()
    reactivated_ids: tuple[str, ...] = ()
    archived_evidence_ids: tuple[str, ...] = ()
    protected_ids: tuple[str, ...] = ()

    @property
    def deleted_ids(self) -> tuple[str, ...]:
        """v0.1 never deletes; always empty."""
        return ()


def _parse_time(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def decay_factor(age_days: float, half_life_days: float) -> float:
    if half_life_days <= 0:
        return 1.0
    return 0.5 ** (max(0.0, age_days) / half_life_days)


def memory_retention_score(
    memory: dict[str, Any],
    *,
    now: datetime,
    policy: ForgettingPolicy = ForgettingPolicy(),
) -> float:
    """Score a memory by decayed importance/confidence value competition."""
    try:
        importance = float(memory.get("importance") or 0.0)
    except (TypeError, ValueError):
        importance = 0.0
    try:
        confidence = float(memory.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    importance_term = max(0.0, min(1.0, importance / 3.0))
    confidence_term = max(0.0, min(1.0, confidence))
    base = 0.65 * importance_term + 0.35 * confidence_term
    anchor = (
        memory.get("last_accessed_at")
        or memory.get("updated_at")
        or memory.get("recorded_at")
        or memory.get("happened_at")
    )
    if anchor:
        try:
            age_days = max(0.0, (now - _parse_time(anchor)).total_seconds() / 86400.0)
            # Valuable memories decay slower: importance stretches the half-life,
            # so value competition protects important experiences longer.
            effective_half_life = policy.half_life_days * (
                1.0 + 9.0 * importance_term
            )
            recency = decay_factor(age_days, effective_half_life)
        except ValueError:
            recency = 1.0
    else:
        recency = 1.0
    score = recency * (0.35 + 0.65 * base)
    return round(max(0.0, min(1.0, score)), 6)


def _has_newer_evidence(conn, memory_id: str, since: str | None, now: str) -> bool:
    row = conn.execute(
        "SELECT MAX(timestamp) AS latest FROM evidence WHERE memory_id = ?",
        (memory_id,),
    ).fetchone()
    latest = row["latest"] if row is not None else None
    if not latest:
        return False
    if since is None:
        return True
    try:
        return _parse_time(latest) > _parse_time(since)
    except ValueError:
        return latest > since


def apply_forgetting_in_txn(
    conn,
    *,
    now: str,
    policy: ForgettingPolicy = ForgettingPolicy(),
    run_id: str | None = None,
) -> ForgettingReport:
    """Apply Active -> Dormant and Dormant -> Active inside an existing txn."""
    now_dt = _parse_time(now)
    rows = conn.execute(
        "SELECT id, importance, confidence, lifecycle_state, core_kind, "
        "happened_at, recorded_at, updated_at, last_accessed_at, dormant_since, "
        "reactivation_count FROM memory_entries "
        "WHERE lifecycle_state IN ('active', 'dormant') ORDER BY id"
    ).fetchall()
    dormant_ids: list[str] = []
    reactivated_ids: list[str] = []
    archived_ids: list[str] = []
    protected_ids: list[str] = []

    for row in rows:
        memory = dict(row)
        memory_id = memory["id"]
        is_core = bool(memory.get("core_kind"))
        state = memory.get("lifecycle_state")
        score = memory_retention_score(memory, now=now_dt, policy=policy)

        if is_core:
            protected_ids.append(memory_id)
            if state == "dormant":
                # A core memory must never stay downgraded.
                conn.execute(
                    "UPDATE memory_entries SET lifecycle_state = 'active', "
                    "dormant_since = NULL, updated_at = ? WHERE id = ?",
                    (now, memory_id),
                )
                reactivated_ids.append(memory_id)
            continue

        if state == "active":
            if score < policy.dormant_threshold:
                conn.execute(
                    "UPDATE memory_entries SET lifecycle_state = 'dormant', "
                    "dormant_since = ?, updated_at = ? WHERE id = ?",
                    (now, now, memory_id),
                )
                dormant_ids.append(memory_id)
                archived = conn.execute(
                    "UPDATE evidence SET archived = 1, archived_at = ? "
                    "WHERE memory_id = ? AND archived = 0",
                    (now, memory_id),
                )
                if archived.rowcount:
                    ids = conn.execute(
                        "SELECT id FROM evidence WHERE memory_id = ? "
                        "ORDER BY rowid",
                        (memory_id,),
                    ).fetchall()
                    archived_ids.extend(r["id"] for r in ids)
            continue

        # Dormant ordinary memory: reactivate when value competition recovers
        # or fresh evidence/access activity arrives after dormancy began.
        dormant_since = memory.get("dormant_since")
        recent_activity = _has_newer_evidence(conn, memory_id, dormant_since, now)
        if dormant_since:
            accessed = memory.get("last_accessed_at")
            if accessed:
                try:
                    recent_activity = recent_activity or (
                        _parse_time(accessed) > _parse_time(dormant_since)
                    )
                except ValueError:
                    pass
        valuable = (
            float(memory.get("importance") or 0.0)
            >= policy.reactivation_importance
            and score >= policy.reactivation_score
        )
        if recent_activity or valuable:
            conn.execute(
                "UPDATE memory_entries SET lifecycle_state = 'active', "
                "dormant_since = NULL, reactivation_count = reactivation_count + 1, "
                "updated_at = ? WHERE id = ?",
                (now, memory_id),
            )
            reactivated_ids.append(memory_id)
            if run_id:
                conn.execute(
                    "UPDATE evidence SET archived = 0, archived_at = NULL "
                    "WHERE memory_id = ? AND archived = 1",
                    (memory_id,),
                )

    return ForgettingReport(
        dormant_ids=tuple(dormant_ids),
        reactivated_ids=tuple(reactivated_ids),
        archived_evidence_ids=tuple(dict.fromkeys(archived_ids)),
        protected_ids=tuple(protected_ids),
    )


def format_forgetting_report(report: ForgettingReport) -> str:
    return (
        f"dormant={list(report.dormant_ids)} "
        f"reactivated={list(report.reactivated_ids)} "
        f"archived_evidence={list(report.archived_evidence_ids)} "
        f"protected={list(report.protected_ids)} deleted={list(report.deleted_ids)}"
    )
