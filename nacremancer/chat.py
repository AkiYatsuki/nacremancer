"""Low-level debug entrypoint for one companion session.

For normal use prefer the installed CLI: ``Nacremancer run --persona ani``.
This module is kept for direct debugging (``python chat.py``).
All wiring, turn orchestration and teardown live in ``runtime.companion``;
this file only owns the terminal loop and process-level lifecycle. On session end
(EOF or Ctrl-C) it closes the companion and triggers session-end dreaming.
"""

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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one companion chat session.")
    parser.add_argument(
        "--ephemeral",
        "--no-memory-write",
        dest="ephemeral",
        action="store_true",
        help=(
            "Temporary session: read long-term state but write neither memory "
            "nor relationship."
        ),
    )
    parser.add_argument(
        "--persona",
        metavar="PATH",
        help=(
            "Persona directory or Markdown file to use for this run "
            "(overrides NACRE_PERSONA)."
        ),
    )
    args = parser.parse_args(argv)

    if args.persona:
        os.environ["NACRE_PERSONA"] = args.persona

    log_path = configure_debug()
    if log_path is not None:
        # stderr, not stdout: the conversation stream stays clean.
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
            # Session end: dream over the facts written during this session.
            companion.dream()


if __name__ == "__main__":
    main()
