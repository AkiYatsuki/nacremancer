"""Manual debug commands for the memory store (MEMORY.md §6.2).

Usage::

    python -m brain.memory recall "Rocinante" --limit 5
    python -m brain.memory rebuild-index

The ``recall`` command prints each memory with its provenance so you can see
exactly what would be injected into the prompt.
"""

import argparse
import sys
from pathlib import Path

from brain.memory import DEFAULT_DB_PATH, Memory
from brain.memory.context import build_recalled_context


def _recall(args) -> int:
    with Memory(Path(args.db)) as memory:
        results = memory.recall(args.query, args.limit)
        if not results:
            print(f"no memories matched {args.query!r}", file=sys.stderr)
            return 1
        for result in results:
            record = result.memory
            print(
                f"[{record.kind} | {record.confidence} | status={record.status} "
                f"| score={result.score:.4f}] {record.id}"
            )
            print(f"  {record.content}")
            for source in result.sources:
                print(f"  <- {source.message_id} ({source.role_at_source})")
        block = build_recalled_context(results)
        if block:
            print("\n--- prompt preview ---")
            print(block)
    return 0


def _rebuild(args) -> int:
    with Memory(Path(args.db)) as memory:
        memory.rebuild_index()
    print("index rebuilt")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brain.memory")
    subparsers = parser.add_subparsers(dest="command", required=True)

    recall_parser = subparsers.add_parser("recall", help="inspect recall results")
    recall_parser.add_argument("query")
    recall_parser.add_argument("--limit", type=int, default=5)
    recall_parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    recall_parser.set_defaults(handler=_recall)

    rebuild_parser = subparsers.add_parser(
        "rebuild-index", help="rebuild the FTS index from stored memories"
    )
    rebuild_parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    rebuild_parser.set_defaults(handler=_rebuild)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
