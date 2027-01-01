"""Pluggable persona loading for Nacremancer.

A persona is the character identity used across chat, dreaming, memory notice,
relationship rendering and session summaries. It is separate from the engine:
Nacremancer ships generic chat/dream contracts plus a minimal example persona,
and users provide their own persona as a directory or a single Markdown file.

Resolution order:
1. ``path`` argument
2. ``NACRE_PERSONA`` environment variable
3. ``personas/local/`` in the repo root (the private/local persona, gitignored)
4. ``personas/example/`` (shipped skeleton)

Directory contract (all files optional except one core file):

    personas/local/
      persona.toml      # name = "Nova"; scene = "You are Nova, ..."
      core.md           # character profile (or persona.md)
      chat-mode.md      # optional override of prompts/chat-mode.md
      dream-mode.md     # optional override of prompts/dream-mode.md

Single-file contract: pass a Markdown file directly. Optional frontmatter
supports ``name`` and ``scene``; otherwise the file stem is the name.

Any ``{name}`` in a persona file or contract is replaced with the persona name.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_PROMPTS_DIR = ROOT / "prompts"
DEFAULT_PERSONA_DIR = ROOT / "personas" / "local"
EXAMPLE_PERSONA_DIR = ROOT / "personas" / "example"
PERSONA_ENV = "NACRE_PERSONA"


class PersonaError(ValueError):
    """Raised when a persona path is missing or malformed."""


@dataclass(frozen=True)
class Persona:
    """One loaded persona, with contracts already name-substituted."""

    name: str
    core: str
    chat_mode: str
    dream_mode: str
    scene: str
    source: Path

    @property
    def subject_id(self) -> str:
        """Stable relationship owner id for this persona (e.g. ``subj_nova``)."""
        return persona_subject_id(self.name)

    @property
    def chat_card(self) -> str:
        """The conversation seed card used as ``messages[0]``."""
        parts = [self.core, self.chat_mode]
        return "\n\n".join(part for part in parts if part) + "\n"


def persona_subject_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return f"subj_{slug or 'agent'}"


def _subst(text: str, name: str) -> str:
    return text.replace("{name}", name)


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse optional ``---`` frontmatter key: value lines from Markdown."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end is None:
        return {}, text
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, "".join(lines[end + 1 :])


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _first_existing(directory: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _read_toml(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PersonaError(f"cannot read persona metadata {path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _default_contract(filename: str) -> str:
    return _read_text(DEFAULT_PROMPTS_DIR / filename)


def _load_directory(directory: Path) -> Persona:
    meta = _read_toml(directory / "persona.toml")
    core_path = _first_existing(directory, ("core.md", "persona.md"))
    if core_path is None:
        raise PersonaError(
            f"persona directory {directory} needs core.md (or persona.md)"
        )
    frontmatter, core_body = _split_frontmatter(_read_text(core_path))
    name = str(meta.get("name") or frontmatter.get("name") or directory.name)
    scene = str(meta.get("scene") or frontmatter.get("scene") or "")
    chat_path = _first_existing(directory, ("chat-mode.md",))
    dream_path = _first_existing(directory, ("dream-mode.md",))
    chat_mode = _read_text(chat_path) if chat_path else _default_contract("chat-mode.md")
    dream_mode = (
        _read_text(dream_path) if dream_path else _default_contract("dream-mode.md")
    )
    return _build_persona(
        name=name,
        core=core_body,
        chat_mode=chat_mode,
        dream_mode=dream_mode,
        scene=scene,
        source=directory,
    )


def _load_file(path: Path) -> Persona:
    frontmatter, core_body = _split_frontmatter(_read_text(path))
    name = str(frontmatter.get("name") or path.stem)
    return _build_persona(
        name=name,
        core=core_body,
        chat_mode=_default_contract("chat-mode.md"),
        dream_mode=_default_contract("dream-mode.md"),
        scene=str(frontmatter.get("scene") or ""),
        source=path,
    )


def _build_persona(
    *,
    name: str,
    core: str,
    chat_mode: str,
    dream_mode: str,
    scene: str,
    source: Path,
) -> Persona:
    name = name.strip()
    if not name:
        raise PersonaError(f"persona at {source} has an empty name")
    core = _subst(core.strip(), name)
    if not core:
        raise PersonaError(f"persona at {source} has an empty core profile")
    scene = _subst(scene.strip(), name) or f"You are {name}, talking with the user"
    return Persona(
        name=name,
        core=core,
        chat_mode=_subst(chat_mode.strip(), name),
        dream_mode=_subst(dream_mode.strip(), name),
        scene=scene,
        source=source,
    )


def resolve_persona_path(path: Path | str | None = None) -> Path:
    if path is not None:
        resolved = Path(path).expanduser()
    else:
        env_path = os.environ.get(PERSONA_ENV, "").strip()
        if env_path:
            resolved = Path(env_path).expanduser()
        elif DEFAULT_PERSONA_DIR.is_dir():
            resolved = DEFAULT_PERSONA_DIR
        else:
            resolved = EXAMPLE_PERSONA_DIR
    if not resolved.exists():
        raise PersonaError(
            f"persona path does not exist: {resolved} (set {PERSONA_ENV} or pass a path)"
        )
    return resolved.resolve()


@lru_cache(maxsize=None)
def _load_cached(path: str) -> Persona:
    resolved = Path(path)
    if resolved.is_dir():
        return _load_directory(resolved)
    return _load_file(resolved)


def load_persona(path: Path | str | None = None) -> Persona:
    """Load and cache the persona at ``path`` (or the resolved default)."""
    return _load_cached(str(resolve_persona_path(path)))


def current_persona() -> Persona:
    """The active persona resolved from ``NACRE_PERSONA``/defaults."""
    return load_persona(None)


def current_name() -> str:
    """The active persona's display name, for prompts and terminal labels."""
    return current_persona().name


def clear_cache() -> None:
    """Forget cached persona loads (useful in tests after changing env/files)."""
    _load_cached.cache_clear()
