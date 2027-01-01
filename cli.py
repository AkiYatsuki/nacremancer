"""Thin root launcher for the installed ``Nacremancer`` CLI.

The implementation lives in :mod:`nacremancer.cli`.
"""

from nacremancer.cli import build_parser, companion_loop, main

__all__ = ["build_parser", "companion_loop", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
