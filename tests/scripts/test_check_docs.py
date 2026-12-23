"""Tests for the markdown link guardrail (``scripts/check_docs.py``)."""

from __future__ import annotations

from pathlib import Path

from scripts.check_docs import _markdown_files, check_paths


def _tree(root: Path, files: dict[str, str]) -> None:
    for relative, source in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _problems(root: Path) -> list[str]:
    return check_paths(_markdown_files(root), root)


def test_valid_link_passes(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "docs/target.md": "# target\n",
            "docs/README.md": "| [`target.md`](target.md) |\n",
        },
    )
    assert _problems(tmp_path) == []


def test_broken_relative_link_is_reported(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {"docs/README.md": "| [`missing.md`](missing.md) |\n"},
    )
    problems = _problems(tmp_path)
    assert len(problems) == 1
    assert "broken link 'missing.md'" in problems[0]
    assert "docs/README.md:1" in problems[0]


def test_external_anchor_and_fragment_links(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "docs/target.md": "# target\n",
            "docs/README.md": (
                "[web](https://example.com/x) "
                "[anchor](#section) "
                "[frag](target.md#section)\n"
            ),
        },
    )
    assert _problems(tmp_path) == []


def test_links_in_fenced_code_and_inline_code_are_ignored(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "docs/README.md": (
                "```\n"
                "[example](does-not-exist.md)\n"
                "```\n"
                "`[example](does-not-exist.md)`\n"
            ),
        },
    )
    assert _problems(tmp_path) == []
