"""User-facing command line entrypoint for Nacremancer.

Usage::

    Nacremancer run --persona ani
    Nacremancer run --ephemeral

``chat.py`` remains the low-level/debug entrypoint; this module is the stable
user interface.
"""

from __future__ import annotations

import argparse
import os
import sys

from nacremancer.debug_log import configure as configure_debug
from nacremancer.runtime import Companion


def companion_loop(companion: Companion) -> None:
    """Reply to each user turn until EOF (Ctrl-D)."""
    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            break
        companion.turn(user_input)


def _run(args: argparse.Namespace) -> int:
    if args.persona:
        os.environ["NACRE_PERSONA"] = args.persona

    log_path = configure_debug()
    if log_path is not None:
        print(f"[debug] trace -> {log_path}", file=sys.stderr, flush=True)

    companion = Companion.open(ephemeral=True if args.ephemeral else None)
    try:
        companion.opening()
        companion_loop(companion)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            companion.close()
        finally:
            companion.dream()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="Nacremancer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Start one companion chat session.")
    run.add_argument(
        "--persona",
        metavar="NAME_OR_PATH",
        help=(
            "Persona name under personas/ (e.g. ani) or a directory/Markdown "
            "path (overrides NACRE_PERSONA)."
        ),
    )
    run.add_argument(
        "--ephemeral",
        "--no-memory-write",
        dest="ephemeral",
        action="store_true",
        help=(
            "Temporary session: read long-term state but write neither memory "
            "nor relationship."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return _run(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
