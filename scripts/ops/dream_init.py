"""Seed an initial Dream run over the existing fact nodes.

Memory v2 starts with a flat layer of ``fact`` nodes and no ``association``
nodes. Dreaming creates those associations incrementally: this script feeds
fact ids to ``nacremancer.memory.dream()`` in small seed batches so each run has a
bounded context and budget.

Continuity entries (``session_scene`` / ``session_summary``) are transient and
are not used as dream seeds.

Run from the repo root::

    python scripts/ops/dream_init.py --dry-run
    python scripts/ops/dream_init.py --batch 4 --max-steps 8
    python scripts/ops/dream_init.py --backend siliconflow --limit 8
    python scripts/ops/dream_init.py --limit 8 --model my-rocinante
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from nacremancer.memory import (  # noqa: E402
    default_db_path,
    SQLite,
    dream,
)
from nacremancer.memory.dream_client import (  # noqa: E402
    SILICONFLOW_DEFAULT_MODEL,
    build_dream_model,
)
from nacremancer.memory.dreaming import (  # noqa: E402
    CONTINUITY_TOPICS,
    DEFAULT_MAX_STEPS,
    DreamModel,
    fact_seed_ids,
    seed_batches,
)
from nacremancer.config import DREAM_BACKEND  # noqa: E402


def run_dream_init(
    db: Path,
    *,
    model: DreamModel | None = None,
    model_name: str | None = None,
    backend: str = DREAM_BACKEND,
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
        dream_model = model or build_dream_model(backend, model_name, num_ctx=num_ctx)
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
    parser.add_argument("--db", default=str(default_db_path()))
    parser.add_argument("--batch", type=int, default=4, help="facts per dream run")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--limit", type=int, default=None, help="max facts to seed")
    parser.add_argument(
        "--backend", choices=("ollama", "siliconflow"), default=DREAM_BACKEND
    )
    parser.add_argument(
        "--model",
        default=None,
        help="model name (default: LLM for ollama; DeepSeek flash for siliconflow)",
    )
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_dream_init(
        Path(args.db),
        model_name=args.model,
        backend=args.backend,
        batch=args.batch,
        max_steps=args.max_steps,
        limit=args.limit,
        num_ctx=args.num_ctx,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
