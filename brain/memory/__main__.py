"""Manual debug commands for the memory store.

Usage::

    python -m brain.memory recall "Rocinante" --limit 5
    python -m brain.memory remember "We fixed the TTS cut-off." \
        --topic "voice" --keyword TTS --with subj_user
    python -m brain.memory remember "We made pasta and went to bed." \
        --topic session_summary --with-whom subj_user

``recall`` prints exactly what would be injected into the prompt. Pass
``--topic session_summary`` to inspect the entry the next session will read.
"""

import argparse
import sys
from pathlib import Path

from brain.memory import DEFAULT_DB_PATH, Memory
from brain.memory.context import build_recalled_context


def _recall(args) -> int:
    with Memory(Path(args.db)) as memory:
        entries = memory.recall(
            args.query,
            limit=args.limit,
            with_whom=args.with_whom,
            topic=args.topic,
        )
        if not entries:
            print(f"no memories matched {args.query!r}", file=sys.stderr)
            return 1
        for entry in entries:
            print(f"{entry.happened_at}  {entry.id}")
            print(f"  {entry.content}")
            if entry.topic or entry.keywords or entry.with_whom:
                print(
                    f"  topic={entry.topic!r} keywords={list(entry.keywords)} "
                    f"with={entry.with_whom!r}"
                )
        block = build_recalled_context(entries)
        if block:
            print("\n--- prompt preview ---")
            print(block)
    return 0


def _remember(args) -> int:
    with Memory(Path(args.db)) as memory:
        memory_id = memory.remember(
            args.content,
            topic=args.topic,
            keywords=args.keywords,
            with_whom=args.with_whom,
            happened_at=args.happened_at,
        )
    print(memory_id)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brain.memory")
    subparsers = parser.add_subparsers(dest="command", required=True)

    recall_parser = subparsers.add_parser("recall", help="inspect recall results")
    recall_parser.add_argument("query")
    recall_parser.add_argument("--limit", type=int, default=5)
    recall_parser.add_argument("--with-whom", dest="with_whom")
    recall_parser.add_argument("--topic")
    recall_parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    recall_parser.set_defaults(handler=_recall)

    remember_parser = subparsers.add_parser("remember", help="append one memory")
    remember_parser.add_argument("content")
    remember_parser.add_argument("--topic")
    remember_parser.add_argument(
        "--keyword", dest="keywords", action="append", default=[]
    )
    remember_parser.add_argument("--with-whom", dest="with_whom")
    remember_parser.add_argument("--happened-at", dest="happened_at")
    remember_parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    remember_parser.set_defaults(handler=_remember)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
