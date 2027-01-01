"""Migrate the legacy relationship SQLite store into Person Profile Markdown.

Each relationship record becomes ``<persona>/memory/persons/<target>.md``.
The existing relationship values, assessments, attitude estimate, timestamps,
and append-only history are copied verbatim; no algorithm or value is changed.
The profile is the new active source of truth, so after migration the runtime
reads and writes the Markdown profile instead of the old database.

Dry run by default; ``--apply`` backs up the SQLite database first with SQLite's
backup API, writes atomically, and verifies ``PRAGMA integrity_check``.  Safe to
re-run: unchanged profiles are skipped.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from nacremancer.person_profile import PersonProfile, PersonProfileStore  # noqa: E402
from nacremancer.relationship.profile_store import (  # noqa: E402
    _assessment_to_dict,
    _attitude_to_dict,
    _change_to_dict,
    _state_to_dict,
)
from nacremancer.legacy.relationship_store import Store  # noqa: E402


def _backup_path(db: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    backups = db.parent / "backups"
    directory = backups if backups.is_dir() else db.parent
    return directory / f"{db.name}.person-bak-{stamp}"


def backup_database(db: Path, target: Path) -> None:
    source = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        destination = sqlite3.connect(target)
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()


def _integrity(db: Path) -> str:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        return str(row[0]) if row else "unknown"
    finally:
        conn.close()


def _state_updated_at(db: Path, record_id: str) -> str | None:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        try:
            row = conn.execute(
                "SELECT updated_at FROM subjective_state WHERE record_id = ?",
                (record_id,),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        return str(row[0]) if row else None
    finally:
        conn.close()


def _payload(record, state_updated_at: str | None) -> tuple[dict, list[dict]]:
    relationship = {
        "record_id": record.id,
        "owner_id": record.owner_id,
        "target_subject_id": record.target_subject_id,
        "created_at": record.created_at,
        "subjective_state": _state_to_dict(record.subjective_state),
        "subjective_state_updated_at": state_updated_at or record.created_at,
        "assessments": [
            _assessment_to_dict(assessment) for assessment in record.assessments
        ],
        "other_attitude_estimate": _attitude_to_dict(
            record.other_attitude_estimate
        ),
    }
    history = [_change_to_dict(change) for change in record.history]
    return relationship, history


def migrate(
    db: Path,
    persons_dir: Path,
    *,
    apply: bool,
    backup: bool = True,
) -> int:
    if not db.exists():
        print(f"no relationship database at {db}", file=sys.stderr)
        return 1

    integrity = _integrity(db)
    if integrity.lower() != "ok":
        print(f"source database integrity check failed: {integrity}", file=sys.stderr)
        return 1

    with Store(db, read_only=True) as legacy:
        records = legacy.list_records()
        subjects = {
            record.target_subject_id: legacy.get_subject(record.target_subject_id)
            for record in records
        }

    store = PersonProfileStore(persons_dir, read_only=not apply)
    pending: list[PersonProfile] = []
    skipped = 0
    for record in records:
        target_id = record.target_subject_id
        subject = subjects.get(target_id)
        relationship, history = _payload(
            record, _state_updated_at(db, record.id)
        )
        aliases = (
            [
                {"platform": alias.platform, "external_id": alias.external_id}
                for alias in subject.aliases
            ]
            if subject is not None
            else []
        )
        existing = store.load(target_id)
        if existing is not None:
            if (
                existing.relationship == relationship
                and existing.relationship_history == history
                and existing.owner_id == record.owner_id
                and existing.aliases == aliases
            ):
                skipped += 1
                continue
            profile = existing
            profile.owner_id = record.owner_id
            profile.subject_kind = subject.kind if subject is not None else "human"
            profile.aliases = aliases
        else:
            profile = PersonProfile(
                person_id=target_id,
                owner_id=record.owner_id,
                subject_kind=subject.kind if subject is not None else "human",
                aliases=aliases,
            )
        profile.relationship = relationship
        profile.relationship_history = history
        pending.append(profile)

    print(f"source: {db}")
    print(f"persons dir: {persons_dir}")
    print(f"records: {len(records)} pending={len(pending)} skipped={skipped}")
    for profile in pending:
        print(
            f"  -> {profile.person_id}: "
            f"{profile.relationship['subjective_state']}"
        )
    if not apply:
        print("dry run; pass --apply to write")
        return 0

    if pending and backup:
        target = _backup_path(db)
        target.parent.mkdir(parents=True, exist_ok=True)
        backup_database(db, target)
        print(f"backup: {target}")

    for profile in pending:
        store.save(profile)
    # Verify what was written is readable and matches the legacy record count.
    check = PersonProfileStore(persons_dir)
    migrated = [p for p in check.list_profiles() if p.relationship is not None]
    if len(migrated) < len(records):
        print(
            f"verification failed: migrated {len(migrated)} < records {len(records)}",
            file=sys.stderr,
        )
        return 1
    print(f"migrated: {len(pending)} profile(s); persisted records: {len(migrated)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    from nacremancer.persona import current_persona

    persona = current_persona()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default=str(persona.relationship_db_path),
        help="legacy relationship SQLite database",
    )
    parser.add_argument(
        "--persons-dir",
        default=str(persona.persons_dir),
        help="target persons/ directory",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the profiles (default is a dry run)",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="skip the SQLite backup before writing",
    )
    args = parser.parse_args(argv)
    return migrate(
        Path(args.db),
        Path(args.persons_dir),
        apply=args.apply,
        backup=not args.no_backup,
    )


if __name__ == "__main__":
    raise SystemExit(main())
