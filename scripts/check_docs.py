"""Static guardrail: relative markdown links must resolve to a real path.

The docs index (``docs/KnownPitfalls/README.md``) is a hand-maintained table of
links; a renamed or never-created entry silently rots into a dead link that
no test catches. This scans the markdown files we own and reports links whose
target does not exist.

Run directly (``scripts/check`` also runs pytest)::

    python scripts/check_docs.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INCLUDE_DIRS = ("docs",)
ROOT_FILES = ("AGENTS.md", "README.md")
SKIP_PARTS = {"__pycache__", ".git", ".pytest_cache", "tmp", ".venv", "node_modules"}

_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_FENCE = re.compile(r"^\s*(```|~~~)")
_INLINE_CODE = re.compile(r"`[^`]*`")
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def _markdown_files(root: Path) -> list[Path]:
    files = [root / name for name in ROOT_FILES if (root / name).is_file()]
    for directory in INCLUDE_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        files.extend(
            path
            for path in sorted(base.rglob("*.md"))
            if not any(part in SKIP_PARTS for part in path.relative_to(root).parts)
        )
    return files


def _link_targets(text: str) -> list[tuple[int, str]]:
    """Return ``(line number, target)`` for links outside code blocks/spans."""
    targets: list[tuple[int, str]] = []
    in_fence = False
    for number, line in enumerate(text.splitlines(), 1):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        stripped = _INLINE_CODE.sub("", line)
        for match in _LINK.finditer(stripped):
            targets.append((number, match.group(1)))
    return targets


def check_paths(files: list[Path], root: Path) -> list[str]:
    problems: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for number, target in _link_targets(text):
            if _SCHEME.match(target) or target.startswith("#"):
                continue
            relative = target.split("#", 1)[0]
            if not relative:
                continue
            if not (path.parent / relative).resolve().exists():
                problems.append(
                    f"{path.relative_to(root)}:{number}: broken link {target!r}"
                )
    return problems


def main() -> int:
    files = _markdown_files(ROOT)
    problems = check_paths(files, ROOT)
    if problems:
        print("docs link check FAILED:")
        for problem in problems:
            print("  " + problem)
        return 1
    print(f"docs link check OK ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
