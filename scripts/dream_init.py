"""Seed an initial Dream run over the existing fact nodes.

Memory v2 starts with a flat layer of ``fact`` nodes and no ``association``
nodes. Dreaming creates those associations incrementally: this script feeds
fact ids to ``brain.memory.dream()`` in small seed batches so each run has a
bounded context and budget.

Continuity entries (``session_scene`` / ``session_summary``) are transient and
are not used as dream seeds.

Run from the repo root::

    python scripts/dream_init.py --dry-run
    python scripts/dream_init.py --batch 4 --max-steps 8
    python scripts/dream_init.py --limit 8 --model my-rocinante
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.memory import (  # noqa: E402
    DEFAULT_DB_PATH,
    OllamaDreamModel,
    SQLite,
    dream,
)
from brain.memory.dreaming import (  # noqa: E402
    DEFAULT_MAX_STEPS,
    DreamModel,
)
from config.models import LLM  # noqa: E402

CONTINUITY_TOPICS = ("session_scene", "session_summary")


def fact_seed_ids(db: Path, *, limit: int | None = None) -> list[str]:
    """Fact ids ordered newest-first, excluding transient continuity topics."""
    store = SQLite(db, read_only=True)
    try:
        nodes = store.recent(limit=limit or 10_000, types=("fact",))
    except sqlite3.OperationalError:
        return []  # database not migrated to v2 yet
    finally:
        store.close()
    ids = [node.id for node in nodes if node.topic not in CONTINUITY_TOPICS]
    return ids[:limit] if limit is not None else ids


def seed_batches(ids: list[str], size: int) -> list[list[str]]:
    size = max(1, size)
    return [ids[index : index + size] for index in range(0, len(ids), size)]


def run_dream_init(
    db: Path,
    *,
    model: DreamModel | None = None,
    model_name: str = LLM,
    batch: int = 4,
    max_steps: int = DEFAULT_MAX_STEPS,
    limit: int | None = None,
    num_ctx: int = 8192,
    dry_run: bool = False,
) -> list[dict]:
    ids = fact_seed_ids(db, limit=limit)
    batches = seed_batches(ids, batch)
    print(f"database: {db}")
    print(f"seed facts: {len(ids)} in {len(batches)} batch(es) of {max(1, batch)}")
    for index, batch_ids in enumerate(batches, 1):
        print(f"  batch {index}: {batch_ids}")
    if dry_run or not batches:
        return []

    store = SQLite(db)
    try:
        dream_model = model or OllamaDreamModel(
            model=model_name, options={"num_ctx": num_ctx}
        )
        reports: list[dict] = []
        for index, batch_ids in enumerate(batches, 1):
            report = dream(store, batch_ids, model=dream_model, max_steps=max_steps)
            reports.append(report)
            print(
                f"batch {index}: created={report['created_associations']} "
                f"edges={report['attached_edges']} "
                f"revised={report['revised_associations']} "
                f"stop={report['stop_reason']} "
                f"calls={report['model_calls']}"
            )
        return reports
    finally:
        store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--batch", type=int, default=4, help="facts per dream run")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--limit", type=int, default=None, help="max facts to seed")
    parser.add_argument("--model", default=LLM)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_dream_init(
        Path(args.db),
        model_name=args.model,
        batch=args.batch,
        max_steps=args.max_steps,
        limit=args.limit,
        num_ctx=args.num_ctx,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
