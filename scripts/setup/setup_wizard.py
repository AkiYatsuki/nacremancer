"""Interactive setup wizard for creating a Nacremancer persona.

Run from the repo root::

    uv run python scripts/setup/setup_wizard.py

The wizard walks through identity, location and profile in four stages and
creates the full per-persona layout::

    personas/<slug>/
      persona.toml          # display name + opening scene
      core.md               # character profile
      prompts/              # chat-mode.md / dream-mode.md (editable overrides)
      memory/               # this persona's isolated memory + relationship stores

Non-interactive usage::

    uv run python scripts/setup/setup_wizard.py --non-interactive \
        --name Mira --path personas/mira --identity "24, curious and calm."
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATE_PROMPTS_DIR = ROOT / "prompts"
PROMPT_FILES = ("chat-mode.md", "dream-mode.md")
TOTAL_STAGES = 4


def slugify_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "persona"


def _split_items(raw: str) -> list[str]:
    items: list[str] = []
    for part in re.split(r"[,\n;，；]+", raw):
        text = part.strip().lstrip("-•").strip()
        if text:
            items.append(text)
    return items


def build_core_markdown(
    name: str,
    *,
    identity: str = "",
    likes: Sequence[str] = (),
    dislikes: Sequence[str] = (),
    background: Sequence[str] = (),
) -> str:
    """Compose a usable character profile from simple wizard answers."""
    name = name.strip()
    lines = [f"# {name} Character Profile", ""]
    identity = identity.strip()
    if identity:
        lines.append(f"- You are {name}. {identity}")
    else:
        lines.append(
            f"- You are {name}, a companion with your own personality, "
            "opinions, and way of speaking."
        )
    if likes:
        lines.extend(["", "## Likes", *[f"- {item}" for item in likes]])
    if dislikes:
        lines.extend(["", "## Dislikes", *[f"- {item}" for item in dislikes]])
    if background:
        lines.extend(["", "## Background / quirks", *[f"- {item}" for item in background]])
    return "\n".join(lines) + "\n"


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _scaffold_prompts(directory: Path) -> None:
    """Create prompts/ + memory/ and seed missing prompt overrides."""
    (directory / "memory").mkdir(parents=True, exist_ok=True)
    prompts_dir = directory / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    for filename in PROMPT_FILES:
        target = prompts_dir / filename
        source = TEMPLATE_PROMPTS_DIR / filename
        if target.exists() or not source.is_file():
            continue
        shutil.copyfile(source, target)


def write_persona(
    directory: Path | str,
    *,
    name: str,
    scene: str,
    core: str,
    force: bool = False,
) -> Path:
    """Create the persona files and its prompts/ + memory/ directories."""
    directory = Path(directory)
    core_path = directory / "core.md"
    if core_path.exists() and not force:
        raise FileExistsError(f"persona already exists: {core_path}")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "persona.toml").write_text(
        f"name = {_toml_string(name)}\nscene = {_toml_string(scene)}\n",
        encoding="utf-8",
    )
    core_path.write_text(core, encoding="utf-8")
    _scaffold_prompts(directory)
    return directory


def _prompt(label: str, default: str = "", input_fn: Callable[[str], str] = input) -> str:
    suffix = f" [{default}]" if default else ""
    value = input_fn(f"{label}{suffix}: ").strip()
    return value or default


def _stage(print_fn: Callable[[str], None], number: int, title: str) -> None:
    print_fn(f"\n[{number}/{TOTAL_STAGES}] {title}")


def _resolve_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def _interactive(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> tuple[str, Path, str, str]:
    _stage(print_fn, 1, "Identity")
    name = args.name or _prompt("Persona name", input_fn=input_fn)
    if not name.strip():
        raise ValueError("persona name is required")
    name = name.strip()

    _stage(print_fn, 2, "Location")
    default_path = args.path or str(Path("personas") / slugify_name(name))
    raw_path = _prompt("Persona directory", default_path, input_fn=input_fn)
    path = _resolve_path(raw_path)

    _stage(print_fn, 3, "Scene")
    scene = args.scene or _prompt(
        "Scene description",
        f"You are {name}, talking with the user",
        input_fn=input_fn,
    )

    _stage(print_fn, 4, "Profile")
    identity = args.identity if args.identity is not None else _prompt(
        "Identity / personality (brief, optional)", input_fn=input_fn
    )
    likes_raw = args.likes if args.likes is not None else _prompt(
        "Likes (comma-separated, optional)", input_fn=input_fn
    )
    dislikes_raw = args.dislikes if args.dislikes is not None else _prompt(
        "Dislikes (comma-separated, optional)", input_fn=input_fn
    )
    background_raw = args.background if args.background is not None else _prompt(
        "Background / quirks (comma-separated, optional)", input_fn=input_fn
    )
    core = build_core_markdown(
        name,
        identity=identity,
        likes=_split_items(likes_raw),
        dislikes=_split_items(dislikes_raw),
        background=_split_items(background_raw),
    )
    print_fn("\n--- core.md preview ---")
    print_fn(core.rstrip())
    print_fn("-----------------------")
    if (path / "core.md").exists() and not args.force:
        answer = _prompt("Directory already has a persona; overwrite? (y/N)", input_fn=input_fn)
        if answer.strip().lower() not in ("y", "yes"):
            raise ValueError("cancelled: persona already exists")
    return name, path, scene, core


def _display_path(path: Path) -> Path | str:
    try:
        return path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return path


def _next_command(path: Path) -> str:
    return f"Nacremancer run --persona {_display_path(path)}"


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(description="Create a Nacremancer persona.")
    parser.add_argument("--path", help="persona directory (default: personas/<name>)")
    parser.add_argument("--name", help="persona display name")
    parser.add_argument("--scene", help="scene description")
    parser.add_argument("--identity", help="brief identity/personality")
    parser.add_argument("--likes", help="comma-separated likes")
    parser.add_argument("--dislikes", help="comma-separated dislikes")
    parser.add_argument("--background", help="comma-separated background/quirks")
    parser.add_argument("--force", action="store_true", help="overwrite an existing persona")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="use CLI flags only and never prompt",
    )
    args = parser.parse_args(argv)

    try:
        if args.non_interactive:
            name = (args.name or "").strip()
            if not name:
                raise ValueError("--name is required with --non-interactive")
            path = _resolve_path(
                args.path or str(Path("personas") / slugify_name(name))
            )
            scene = args.scene or f"You are {name}, talking with the user"
            core = build_core_markdown(
                name,
                identity=args.identity or "",
                likes=_split_items(args.likes or ""),
                dislikes=_split_items(args.dislikes or ""),
                background=_split_items(args.background or ""),
            )
        else:
            name, path, scene, core = _interactive(
                args, input_fn=input_fn, print_fn=print_fn
            )

        write_persona(path, name=name, scene=scene, core=core, force=args.force)
        # Validate through the same loader the runtime uses.
        sys.path.insert(0, str(ROOT))
        from nacremancer.persona import load_persona

        persona = load_persona(path)
        display = _display_path(path)
        print_fn(f"Created persona {persona.name!r} at {display}")
        print_fn(f"Memory: {display}/memory/ (isolated per persona)")
        print_fn(f"Prompts: {display}/prompts/ (edit chat-mode.md / dream-mode.md)")
        print_fn(f"Next: {_next_command(path)}")
        return 0
    except (ValueError, FileExistsError) as exc:
        print_fn(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
