"""Static guardrail: every ``from <internal> import <name>`` must resolve.

The entrypoints (``chat.py`` / ``runtime.companion``) are mostly untested
glue, so an entrypoint that imports a name its own file no longer ships could
still pass the whole test suite. That is exactly how ``chat.py`` briefly
imported ``iter_without_context_blocks`` from a module that did not define it —
365 green tests, unimportable entrypoint.

This parses instead of importing: no side effects, no third-party deps, and it
catches "cannot import name X" across our own packages.

Run directly (``scripts/check`` also runs pytest)::

    python scripts/check_imports.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Top-level packages / modules we own. Anything that resolves to a file under
# this root is also treated as internal (so this checker works on a temp tree in
# its own tests); third-party modules resolve to nothing here and are skipped.
PACKAGES = ("brain", "session", "relationship", "voice", "config")
ROOT_MODULES = ("chat", "cli", "runtime", "debug_log", "timing")
# ``runtime`` is a package; its top-level module name still resolves internally.

_COMPOUND = tuple(
    kind
    for kind in (
        ast.If,
        ast.Try,
        getattr(ast, "TryStar", None),
        ast.With,
        ast.AsyncWith,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Match,
    )
    if kind is not None
)


def _module_file(root: Path, module: str) -> Path | None:
    """Resolve a dotted module name to its ``.py`` file or package ``__init__``."""
    base = root.joinpath(*module.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _is_internal(module: str | None, root: Path) -> bool:
    if not module:
        return False
    top = module.split(".")[0]
    if top in PACKAGES or top in ROOT_MODULES:
        return True
    return _module_file(root, top) is not None


def _add_targets(node: ast.AST, names: set[str]) -> None:
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for element in node.elts:
            _add_targets(element, names)
    elif isinstance(node, ast.Starred):
        _add_targets(node.value, names)


def _collect(body: list[ast.stmt], names: set[str]) -> None:
    """Module-scope bound names; recurse into compound statements, not into
    function/class bodies (a name local to a function is not importable)."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(
                    "*"
                    if alias.name == "*"
                    else alias.asname or alias.name.split(".")[0]
                )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                _add_targets(target, names)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            _add_targets(node.target, names)
        elif isinstance(node, _COMPOUND):
            for field in ("body", "orelse", "finalbody"):
                _collect(getattr(node, field, []) or [], names)
            for handler in getattr(node, "handlers", []):
                _collect(handler.body, names)
            for case in getattr(node, "cases", []):
                _collect(case.body, names)


def _defined_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    _collect(tree.body, names)
    return names


def check_paths(files: list[Path], root: Path) -> list[str]:
    """Return one message per unresolved internal import; empty means clean."""
    problems: list[str] = []
    cache: dict[Path, set[str]] = {}
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            problems.append(f"{path.relative_to(root)}: syntax error: {exc}")
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level != 0:
                continue
            if not _is_internal(node.module, root):
                continue
            target = _module_file(root, node.module)
            if target is None:
                problems.append(
                    f"{path.relative_to(root)}:{node.lineno}: "
                    f"cannot resolve module {node.module!r}"
                )
                continue
            if target not in cache:
                try:
                    cache[target] = _defined_names(target)
                except SyntaxError as exc:
                    problems.append(f"{target.relative_to(root)}: syntax error: {exc}")
                    cache[target] = {"*"}
            names = cache[target]
            if "*" in names:
                continue
            for alias in node.names:
                if alias.name == "*" or alias.name in names:
                    continue
                if _module_file(root, f"{node.module}.{alias.name}") is not None:
                    continue  # importing a submodule
                problems.append(
                    f"{path.relative_to(root)}:{node.lineno}: "
                    f"{node.module!r} has no name {alias.name!r}"
                )
    return problems


def _project_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for package in PACKAGES:
        directory = root / package
        if directory.is_dir():
            files.extend(
                path
                for path in sorted(directory.rglob("*.py"))
                if "legacy" not in path.relative_to(root).parts
            )
    for module in ROOT_MODULES:
        path = root / f"{module}.py"
        if path.is_file():
            files.append(path)
    return files


def main() -> int:
    files = _project_files(ROOT)
    problems = check_paths(files, ROOT)
    if problems:
        print("internal import check FAILED:")
        for problem in problems:
            print("  " + problem)
        return 1
    print(f"internal import check OK ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
