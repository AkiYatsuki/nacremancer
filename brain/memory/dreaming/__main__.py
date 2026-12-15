"""Manual Dreaming trigger: ``python -m brain.memory.dreaming``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from brain.memory.dreaming.run import Dreaming

from brain.memory import DEFAULT_DB_PATH, Memory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one Dreaming cycle manually.")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Memory SQLite database path (default: data/memory/ani_memory.sqlite3).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Reuse/retry this run id; omit to start a fresh run.",
    )
    args = parser.parse_args(argv)

    with Memory(args.db) as memory, Dreaming(memory) as dreaming:
        result = dreaming.run_once(run_id=args.run_id)
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "status": result.status,
                "memory_ids": list(result.memory_ids),
                "input_checkpoint": result.input_checkpoint,
                "output_checkpoint": result.output_checkpoint,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
