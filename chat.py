"""Companion entrypoint: read a line, run one turn, repeat.

All wiring, turn orchestration and teardown live in ``runtime.companion``; this
file only owns the terminal loop and process-level lifecycle.
"""

import sys

from debug_log import configure as configure_debug
from runtime import Companion


def companion_loop(companion: Companion) -> None:
    """Reply to each user turn until EOF (Ctrl-D)."""
    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            break
        companion.turn(user_input)


def main() -> None:
    log_path = configure_debug()
    if log_path is not None:
        # stderr, not stdout: the conversation stream stays clean.
        print(f"[debug] trace -> {log_path}", file=sys.stderr, flush=True)

    companion = Companion.open()
    try:
        companion.opening()
        companion_loop(companion)
    except KeyboardInterrupt:
        pass
    finally:
        companion.close()


if __name__ == "__main__":
    main()
