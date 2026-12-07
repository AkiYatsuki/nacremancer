"""Tests for the static internal-import guardrail (``scripts/check_imports.py``).

Builds throwaway trees under ``tmp_path`` so nothing here imports project
modules (``chat.py`` / ``runtime.py`` are off-limits: import-time side effects
touch ``data/``).
"""

from __future__ import annotations

from pathlib import Path

from scripts.check_imports import check_paths


def _tree(root: Path, files: dict[str, str]) -> None:
    for relative, source in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _problems(root: Path) -> list[str]:
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    return check_paths(files, root)


def test_resolves_module_level_names(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": (
                "def helper() -> None:\n"
                "    pass\n"
                "\n"
                "class Thing:\n"
                "    pass\n"
                "\n"
                "CONST = 1\n"
                "import json\n"
            ),
            "pkg/user.py": ("from pkg.mod import helper, Thing, CONST, json\n"),
        },
    )
    assert _problems(tmp_path) == []


def test_reports_missing_name(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": "def helper() -> None:\n    pass\n",
            "pkg/user.py": "from pkg.mod import helper, missing\n",
        },
    )
    problems = _problems(tmp_path)
    assert len(problems) == 1
    assert "has no name 'missing'" in problems[0]


def test_function_locals_are_not_exports(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": "def outer() -> None:\n    def inner() -> None:\n        pass\n",
            "pkg/user.py": "from pkg.mod import inner\n",
        },
    )
    problems = _problems(tmp_path)
    assert len(problems) == 1
    assert "'inner'" in problems[0]


def test_submodule_import_is_allowed(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/sub.py": "VALUE = 1\n",
            "pkg/user.py": "from pkg import sub\n",
        },
    )
    assert _problems(tmp_path) == []


def test_star_import_is_allowed(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "pkg/__init__.py": "from pkg.mod import *\n",
            "pkg/mod.py": "VALUE = 1\n",
            "pkg/user.py": "from pkg import anything\n",
        },
    )
    assert _problems(tmp_path) == []


def test_third_party_import_is_skipped(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/user.py": "from ollama import chat\n",
        },
    )
    assert _problems(tmp_path) == []


def test_relative_import_is_skipped(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": "VALUE = 1\n",
            "pkg/user.py": "from .mod import VALUE\n",
        },
    )
    assert _problems(tmp_path) == []
