"""Thin root debug launcher; the implementation lives in :mod:`nacremancer.chat`."""

from nacremancer.chat import companion_loop, main

__all__ = ["companion_loop", "main"]

if __name__ == "__main__":
    main()
