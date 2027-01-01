"""Interactive setup wizard for creating a Nacremancer persona.

Run from the repo root::

    uv run python scripts/setup_wizard.py

It writes ``persona.toml`` + ``core.md`` into the chosen persona directory.
The directory is gitignored unless it is ``personas/example``. For multiple
personas, put each in its own directory under ``personas/`` (for example
``personas/mira``) and select it with ``--persona`` or ``NACRE_PERSONA``.

Non-interactive usage::

    uv run python scripts/setup_wizard.py --non-interactive \
        --name Mira --path personas/mira --identity "24, curious and calm."
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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


def write_persona(
    directory: Path | str,
    *,
    name: str,
    scene: str,
    core: str,
    force: bool = False,
) -> Path:
    """Create ``persona.toml`` and ``core.md`` in ``directory``."""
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
    return directory


def _prompt(label: str, default: str = "", input_fn: Callable[[str], str] = input) -> str:
    suffix = f" [{default}]" if default else ""
    value = input_fn(f"{label}{suffix}: ").strip()
    return value or default


def _interactive(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> tuple[str, Path, str, list[str], list[str], list[str], str]:
    name = args.name or _prompt("Persona name", input_fn=input_fn)
    if not name:
        raise ValueError("persona name is required")

    default_rel = Path("personas") / slugify_name(name)
    if not (ROOT / "personas" / "local").exists():
        default_rel = Path("personas") / "local"
    default_path = str(args.path or default_rel)
    raw_path = _prompt("Persona directory", default_path, input_fn=input_fn)
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = ROOT / path

    scene = args.scene or _prompt(
        "Scene description",
        f"You are {name}, talking with the user",
        input_fn=input_fn,
    )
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
    print_fn("-----------------------\n")
    if (path / "core.md").exists() and not args.force:
        answer = _prompt("Directory already has a persona; overwrite? (y/N)", input_fn=input_fn)
        if answer.strip().lower() not in ("y", "yes"):
            raise ValueError("cancelled: persona already exists")
    return name, path, scene, _split_items(likes_raw), _split_items(dislikes_raw), _split_items(background_raw), core


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(description="Create a Nacremancer persona.")
    parser.add_argument("--path", help="persona directory (default: personas/local or personas/<name>)")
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
            path = Path(args.path or (Path("personas") / slugify_name(name))).expanduser()
            if not path.is_absolute():
                path = ROOT / path
            scene = args.scene or f"You are {name}, talking with the user"
            likes = _split_items(args.likes or "")
            dislikes = _split_items(args.dislikes or "")
            background = _split_items(args.background or "")
            core = build_core_markdown(
                name,
                identity=args.identity or "",
                likes=likes,
                dislikes=dislikes,
                background=background,
            )
        else:
            name, path, scene, likes, dislikes, background, core = _interactive(
                args, input_fn=input_fn, print_fn=print_fn
            )

        write_persona(path, name=name, scene=scene, core=core, force=args.force)
        # Validate through the same loader the runtime uses.
        sys.path.insert(0, str(ROOT))
        from persona import load_persona

        persona = load_persona(path)
        try:
            display_path = path.relative_to(ROOT)
        except ValueError:
            display_path = path
        print_fn(f"Created persona {persona.name!r} at {display_path}")
        if path.resolve() == (ROOT / "personas" / "local").resolve():
            print_fn("Next: uv run python chat.py")
        else:
            print_fn(f"Next: uv run python chat.py --persona {display_path}")
        return 0
    except (ValueError, FileExistsError) as exc:
        print_fn(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
