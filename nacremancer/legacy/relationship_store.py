"""SQLite storage for relationship subjects, records, and history.

One local ``sqlite3`` file, one connection and ``PRAGMA user_version``
migrations, mirroring ``brain/memory/store.py``. History rows and channel
aliases are append-only in spirit: subjects may be re-upserted as a whole,
but nothing here mutates an existing history row.

All timestamps are stored as ISO-8601 UTC strings supplied by the facade.
"""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Self, cast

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

# Bump when a migration is added; each entry upgrades v(n) -> v(n+1).
SCHEMA_VERSION = 1

_MIGRATIONS: dict[int, list[str]] = {
    1: [
        """
        CREATE TABLE IF NOT EXISTS subjects (
            id   TEXT PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN ('human', 'agent'))
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS subject_aliases (
            subject_id  TEXT NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
            platform    TEXT NOT NULL,
            external_id TEXT NOT NULL,
            PRIMARY KEY (platform, external_id)
        )
        """,
        (
            "CREATE INDEX IF NOT EXISTS idx_subject_aliases_subject "
            "ON subject_aliases(subject_id)"
        ),
        """
        CREATE TABLE IF NOT EXISTS relationship_records (
            id                TEXT PRIMARY KEY,
            owner_id          TEXT NOT NULL REFERENCES subjects(id),
            target_subject_id TEXT NOT NULL REFERENCES subjects(id),
            created_at        TEXT NOT NULL,
            UNIQUE (owner_id, target_subject_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS subjective_state (
            record_id   TEXT PRIMARY KEY
                        REFERENCES relationship_records(id) ON DELETE CASCADE,
            familiarity REAL,
            affinity    REAL,
            trust       REAL,
            comfort     REAL,
            updated_at  TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS relationship_assessments (
            record_id    TEXT NOT NULL
                         REFERENCES relationship_records(id) ON DELETE CASCADE,
            type_id      TEXT NOT NULL,
            status       TEXT NOT NULL CHECK (
                status IN ('candidate', 'active', 'dormant', 'ended')),
            basis        TEXT NOT NULL,
            confidence   REAL,
            evidence_ids TEXT NOT NULL DEFAULT '[]',
            assessed_at  TEXT,
            PRIMARY KEY (record_id, type_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS assessment_confirmations (
            record_id   TEXT NOT NULL,
            type_id     TEXT NOT NULL,
            party_id    TEXT NOT NULL,
            evidence_id TEXT NOT NULL,
            intent      TEXT NOT NULL CHECK (intent IN ('affirm', 'decline')),
            recorded_at TEXT NOT NULL,
            PRIMARY KEY (record_id, type_id, party_id, evidence_id),
            FOREIGN KEY (record_id, type_id)
                REFERENCES relationship_assessments(record_id, type_id)
                ON DELETE CASCADE
        )
        """,
        (
            "CREATE INDEX IF NOT EXISTS idx_assessment_confirmations "
            "ON assessment_confirmations(record_id, type_id)"
        ),
        """
        CREATE TABLE IF NOT EXISTS attitude_estimates (
            record_id    TEXT PRIMARY KEY
                         REFERENCES relationship_records(id) ON DELETE CASCADE,
            estimate     TEXT NOT NULL CHECK (
                estimate IN ('unknown', 'positive', 'neutral', 'negative',
                             'uncertain')),
            confidence   REAL,
            evidence_ids TEXT NOT NULL DEFAULT '[]',
            assessed_at  TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS relationship_changes (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id    TEXT NOT NULL
                         REFERENCES relationship_records(id) ON DELETE CASCADE,
            changed_at   TEXT NOT NULL,
            changes      TEXT NOT NULL,
            evidence_ids TEXT NOT NULL DEFAULT '[]',
            source       TEXT NOT NULL,
            reason       TEXT,
            confidence   REAL
        )
        """,
        (
            "CREATE INDEX IF NOT EXISTS idx_relationship_changes_record "
            "ON relationship_changes(record_id, id)"
        ),
    ],
}


def _dump_ids(ids: tuple[str, ...] | list[str]) -> str:
    return json.dumps(list(ids), ensure_ascii=False)


def _load_ids(raw: str | None) -> tuple[str, ...]:
    return tuple(json.loads(raw or "[]"))


class _TransactionConnection:
    """Connection proxy that suppresses per-method commits in a transaction.

    Existing write methods use ``with self._conn:``, which commits on exit. A
    :meth:`Store.transaction` swaps in this proxy so the outer transaction is
    the only commit/rollback boundary.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def __getattr__(self, name):
        return getattr(self._connection, name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class Store:
    """Owns one ``sqlite3`` connection and brings it to the current schema."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        if read_only:
            if not self.path.exists():
                raise FileNotFoundError(self.path)
            self._conn = sqlite3.connect(
                f"{self.path.resolve().as_uri()}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Read by the main thread for prompt context, written by the background
            # notice worker. The serialized threading mode (sqlite3.threadsafety == 3)
            # serializes access to one connection, so the per-thread guard can be off;
            # busy_timeout absorbs the brief in-flight windows.
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if not read_only:
            self._migrate()

    # -- schema ------------------------------------------------------------

    def _migrate(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            current = self._conn.execute("PRAGMA user_version").fetchone()[0]
            for version in range(current + 1, SCHEMA_VERSION + 1):
                for statement in _MIGRATIONS[version]:
                    self._conn.execute(statement)
                self._conn.execute(f"PRAGMA user_version = {version}")
        except BaseException:
            self._conn.rollback()
            raise
        else:
            self._conn.commit()

    @contextmanager
    def transaction(self):
        """Run several store writes as one atomic transaction.

        Nested use reuses the outer transaction. Any exception rolls the whole
        unit back, so a failure mid-commit cannot leave partial state behind.
        """
        depth = getattr(self, "_transaction_depth", 0)
        if depth:
            self._transaction_depth = depth + 1
            try:
                yield self
            finally:
                self._transaction_depth = depth
            return

        connection = cast(sqlite3.Connection, self._conn)
        connection.execute("BEGIN")
        self._conn = _TransactionConnection(connection)
        self._transaction_depth = 1
        try:
            yield self
        except BaseException:
            connection.rollback()
            raise
        else:
            connection.commit()
        finally:
            self._conn = connection
            self._transaction_depth = 0

    # -- subjects ----------------------------------------------------------

    def upsert_subject(self, subject: Subject) -> None:
        """Write the subject and replace its alias set with ``subject.aliases``.

        An alias already owned by a different subject is never stolen: the
        transaction is rolled back and ``ValueError`` is raised (§7).
        """
        with self._conn:
            for alias in subject.aliases:
                owner = self._alias_owner(alias)
                if owner is not None and owner != subject.id:
                    raise ValueError(
                        f"alias ({alias.platform!r}, {alias.external_id!r}) "
                        f"already belongs to {owner!r}"
                    )
            self._conn.execute(
                "INSERT INTO subjects (id, kind) VALUES (?, ?) "
                "ON CONFLICT(id) DO UPDATE SET kind = excluded.kind",
                (subject.id, subject.kind),
            )
            self._conn.execute(
                "DELETE FROM subject_aliases WHERE subject_id = ?", (subject.id,)
            )
            self._conn.executemany(
                "INSERT INTO subject_aliases (subject_id, platform, external_id) "
                "VALUES (?, ?, ?)",
                [(subject.id, a.platform, a.external_id) for a in subject.aliases],
            )

    def get_subject(self, subject_id: str) -> Subject | None:
        row = self._conn.execute(
            "SELECT id, kind FROM subjects WHERE id = ?", (subject_id,)
        ).fetchone()
        return self._subject_from_row(row) if row else None

    def find_subject_by_alias(self, platform: str, external_id: str) -> Subject | None:
        row = self._conn.execute(
            "SELECT subject_id FROM subject_aliases "
            "WHERE platform = ? AND external_id = ?",
            (platform, external_id),
        ).fetchone()
        return self.get_subject(row["subject_id"]) if row else None

    def add_alias(self, subject_id: str, alias: ChannelIdentity) -> None:
        """Attach one explicit alias; conflicting ownership is rejected (§7)."""
        with self._conn:
            if self.get_subject(subject_id) is None:
                raise ValueError(f"unknown subject {subject_id!r}")
            owner = self._alias_owner(alias)
            if owner is not None and owner != subject_id:
                raise ValueError(
                    f"alias ({alias.platform!r}, {alias.external_id!r}) "
                    f"already belongs to {owner!r}"
                )
            self._conn.execute(
                "INSERT OR IGNORE INTO subject_aliases "
                "(subject_id, platform, external_id) VALUES (?, ?, ?)",
                (subject_id, alias.platform, alias.external_id),
            )

    def _alias_owner(self, alias: ChannelIdentity) -> str | None:
        row = self._conn.execute(
            "SELECT subject_id FROM subject_aliases "
            "WHERE platform = ? AND external_id = ?",
            (alias.platform, alias.external_id),
        ).fetchone()
        return row["subject_id"] if row else None

    def _subject_from_row(self, row: sqlite3.Row) -> Subject:
        aliases = [
            ChannelIdentity(platform=r["platform"], external_id=r["external_id"])
            for r in self._conn.execute(
                "SELECT platform, external_id FROM subject_aliases "
                "WHERE subject_id = ? ORDER BY platform, external_id",
                (row["id"],),
            )
        ]
        return Subject(id=row["id"], kind=row["kind"], aliases=aliases)

    # -- records -----------------------------------------------------------

    def insert_record(self, record: RelationshipRecord) -> None:
        """Insert the durable record plus its initial (all-unknown) state.

        Assessments, attitude estimates, and history are written through their
        own methods; ``create_record`` starts them empty and later slices fill
        them in.
        """
        state = record.subjective_state
        with self._conn:
            self._conn.execute(
                "INSERT INTO relationship_records "
                "(id, owner_id, target_subject_id, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    record.id,
                    record.owner_id,
                    record.target_subject_id,
                    record.created_at,
                ),
            )
            self._conn.execute(
                "INSERT INTO subjective_state "
                "(record_id, familiarity, affinity, trust, comfort, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    state.familiarity,
                    state.affinity,
                    state.trust,
                    state.comfort,
                    record.created_at,
                ),
            )

    def get_record(
        self, target_subject_id: str, owner_id: str | None = None
    ) -> RelationshipRecord | None:
        rows = self._conn.execute(
            "SELECT id, owner_id, target_subject_id, created_at "
            "FROM relationship_records WHERE target_subject_id = ?"
            + (" AND owner_id = ?" if owner_id is not None else "")
            + " ORDER BY created_at, id",
            (target_subject_id, owner_id)
            if owner_id is not None
            else (target_subject_id,),
        ).fetchall()
        if not rows:
            return None
        if len(rows) > 1:
            raise ValueError(
                f"multiple relationship records for target {target_subject_id!r}; "
                "pass owner_id"
            )
        return self._load_record(rows[0])

    def get_record_by_id(self, record_id: str) -> RelationshipRecord | None:
        row = self._conn.execute(
            "SELECT id, owner_id, target_subject_id, created_at "
            "FROM relationship_records WHERE id = ?",
            (record_id,),
        ).fetchone()
        return self._load_record(row) if row else None

    def list_records(self, owner_id: str | None = None) -> list[RelationshipRecord]:
        rows = self._conn.execute(
            "SELECT id, owner_id, target_subject_id, created_at "
            "FROM relationship_records"
            + (" WHERE owner_id = ?" if owner_id is not None else "")
            + " ORDER BY created_at, id",
            (owner_id,) if owner_id is not None else (),
        ).fetchall()
        return [self._load_record(row) for row in rows]

    def _load_record(self, row: sqlite3.Row) -> RelationshipRecord:
        record_id = row["id"]
        return RelationshipRecord(
            id=record_id,
            owner_id=row["owner_id"],
            target_subject_id=row["target_subject_id"],
            created_at=row["created_at"],
            subjective_state=self.load_subjective_state(record_id) or SubjectiveState(),
            assessments=self.load_assessments(record_id),
            other_attitude_estimate=self.load_attitude(record_id),
            history=self.get_changes(record_id),
        )

    # -- subjective state (§3) --------------------------------------------

    def save_subjective_state(
        self, record_id: str, state: SubjectiveState, updated_at: str
    ) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO subjective_state "
                "(record_id, familiarity, affinity, trust, comfort, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(record_id) DO UPDATE SET "
                "familiarity = excluded.familiarity, "
                "affinity = excluded.affinity, "
                "trust = excluded.trust, "
                "comfort = excluded.comfort, "
                "updated_at = excluded.updated_at",
                (
                    record_id,
                    state.familiarity,
                    state.affinity,
                    state.trust,
                    state.comfort,
                    updated_at,
                ),
            )

    def load_subjective_state(self, record_id: str) -> SubjectiveState | None:
        row = self._conn.execute(
            "SELECT familiarity, affinity, trust, comfort "
            "FROM subjective_state WHERE record_id = ?",
            (record_id,),
        ).fetchone()
        return SubjectiveState(**dict(row)) if row else None

    # -- assessments (§5, §6) ---------------------------------------------

    def upsert_assessment(
        self, record_id: str, assessment: RelationshipAssessment
    ) -> None:
        """Replace the current snapshot for one ``(record, type)`` pair."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO relationship_assessments "
                "(record_id, type_id, status, basis, confidence, evidence_ids, "
                "assessed_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(record_id, type_id) DO UPDATE SET "
                "status = excluded.status, "
                "basis = excluded.basis, "
                "confidence = excluded.confidence, "
                "evidence_ids = excluded.evidence_ids, "
                "assessed_at = excluded.assessed_at",
                (
                    record_id,
                    assessment.type_id,
                    assessment.status,
                    assessment.basis,
                    assessment.confidence,
                    _dump_ids(assessment.evidence_ids),
                    assessment.assessed_at,
                ),
            )
            self._conn.execute(
                "DELETE FROM assessment_confirmations "
                "WHERE record_id = ? AND type_id = ?",
                (record_id, assessment.type_id),
            )
            self._conn.executemany(
                "INSERT INTO assessment_confirmations "
                "(record_id, type_id, party_id, evidence_id, intent, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        record_id,
                        assessment.type_id,
                        c.party_id,
                        c.evidence_id,
                        c.intent,
                        c.recorded_at,
                    )
                    for c in assessment.confirmations
                ],
            )

    def load_assessments(self, record_id: str) -> list[RelationshipAssessment]:
        rows = self._conn.execute(
            "SELECT type_id, status, basis, confidence, evidence_ids, assessed_at "
            "FROM relationship_assessments WHERE record_id = ? ORDER BY type_id",
            (record_id,),
        ).fetchall()
        return [
            RelationshipAssessment(
                type_id=row["type_id"],
                status=row["status"],
                basis=row["basis"],
                confidence=row["confidence"],
                evidence_ids=_load_ids(row["evidence_ids"]),
                confirmations=self._load_confirmations(record_id, row["type_id"]),
                assessed_at=row["assessed_at"],
            )
            for row in rows
        ]

    def _load_confirmations(
        self, record_id: str, type_id: str
    ) -> tuple[PartyConfirmation, ...]:
        rows = self._conn.execute(
            "SELECT party_id, evidence_id, intent, recorded_at "
            "FROM assessment_confirmations "
            "WHERE record_id = ? AND type_id = ? ORDER BY recorded_at, party_id",
            (record_id, type_id),
        ).fetchall()
        return tuple(
            PartyConfirmation(
                party_id=row["party_id"],
                evidence_id=row["evidence_id"],
                intent=row["intent"],
                recorded_at=row["recorded_at"],
            )
            for row in rows
        )

    # -- other-attitude estimate (§4) -------------------------------------

    def save_attitude(self, record_id: str, estimate: AttitudeEstimate) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO attitude_estimates "
                "(record_id, estimate, confidence, evidence_ids, assessed_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(record_id) DO UPDATE SET "
                "estimate = excluded.estimate, "
                "confidence = excluded.confidence, "
                "evidence_ids = excluded.evidence_ids, "
                "assessed_at = excluded.assessed_at",
                (
                    record_id,
                    estimate.estimate,
                    estimate.confidence,
                    _dump_ids(estimate.evidence_ids),
                    estimate.assessed_at,
                ),
            )

    def load_attitude(self, record_id: str) -> AttitudeEstimate | None:
        row = self._conn.execute(
            "SELECT estimate, confidence, evidence_ids, assessed_at "
            "FROM attitude_estimates WHERE record_id = ?",
            (record_id,),
        ).fetchone()
        return (
            AttitudeEstimate(
                estimate=row["estimate"],
                confidence=row["confidence"],
                evidence_ids=_load_ids(row["evidence_ids"]),
                assessed_at=row["assessed_at"],
            )
            if row
            else None
        )

    # -- append-only history (§9) -----------------------------------------

    def append_change(self, record_id: str, change: RelationshipChange) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO relationship_changes "
                "(record_id, changed_at, changes, evidence_ids, source, reason, "
                "confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    record_id,
                    change.changed_at,
                    json.dumps(change.changes, ensure_ascii=False, sort_keys=True),
                    _dump_ids(change.evidence_ids),
                    change.source,
                    change.reason,
                    change.confidence,
                ),
            )

    def get_changes(self, record_id: str) -> list[RelationshipChange]:
        rows = self._conn.execute(
            "SELECT changed_at, changes, evidence_ids, source, reason, confidence "
            "FROM relationship_changes WHERE record_id = ? ORDER BY id",
            (record_id,),
        ).fetchall()
        return [
            RelationshipChange(
                changed_at=row["changed_at"],
                changes=json.loads(row["changes"]),
                evidence_ids=_load_ids(row["evidence_ids"]),
                source=row["source"],
                reason=row["reason"],
                confidence=row["confidence"],
            )
            for row in rows
        ]

    # -- maintenance -------------------------------------------------------

    def export_dict(self) -> dict:
        """Portable dump of subjects and full relationship records."""
        subjects = [
            asdict(subject)
            for subject in (
                self.get_subject(row["id"])
                for row in self._conn.execute("SELECT id FROM subjects ORDER BY id")
            )
            if subject is not None
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "subjects": subjects,
            "records": [asdict(record) for record in self.list_records()],
        }

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
