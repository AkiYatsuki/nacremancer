"""Tests for the interactive persona setup wizard."""

from __future__ import annotations

import pytest

from nacremancer.persona import clear_cache, load_persona
from scripts.setup.setup_wizard import (
    build_core_markdown,
    main,
    slugify_name,
    write_persona,
)


def test_slugify_name():
    assert slugify_name("Mira Prime") == "mira-prime"
    assert slugify_name("  ") == "persona"


def test_build_core_markdown_includes_optional_sections():
    core = build_core_markdown(
        "Mira",
        identity="24, curious and calm.",
        likes=["rain", "tea"],
        dislikes=["loud places"],
        background=["collects old maps"],
    )
    assert core.startswith("# Mira Character Profile")
    assert "- You are Mira. 24, curious and calm." in core
    assert "## Likes\n- rain\n- tea" in core
    assert "## Dislikes\n- loud places" in core
    assert "## Background / quirks\n- collects old maps" in core


def test_build_core_markdown_works_without_optional_answers():
    core = build_core_markdown("Mira")
    assert "- You are Mira, a companion" in core
    assert "## Likes" not in core


def test_write_persona_creates_loadable_persona_and_guards_overwrite(tmp_path):
    target = tmp_path / "mira"
    write_persona(
        target,
        name="Mira",
        scene="You are Mira at the cafe.",
        core="# Mira Character Profile\n\n- You are Mira.\n",
        force=False,
    )
    persona = load_persona(target)
    assert persona.name == "Mira"
    assert persona.scene == "You are Mira at the cafe."

    with pytest.raises(FileExistsError):
        write_persona(
            target,
            name="Mira 2",
            scene="x",
            core="# Mira 2\n",
            force=False,
        )
    write_persona(
        target,
        name="Mira 2",
        scene="x",
        core="# Mira 2\n",
        force=True,
    )
    clear_cache()
    assert load_persona(target).name == "Mira 2"


def test_wizard_non_interactive_creates_persona(tmp_path):
    target = tmp_path / "nova-test"
    out: list[str] = []
    code = main(
        [
            "--non-interactive",
            "--name",
            "Nova Test",
            "--path",
            str(target),
            "--identity",
            "warm and curious",
            "--likes",
            "tea, rain, ; books",
            "--force",
        ],
        print_fn=out.append,
    )
    assert code == 0
    assert (target / "core.md").is_file()
    assert (target / "prompts" / "chat-mode.md").is_file()
    assert (target / "prompts" / "dream-mode.md").is_file()
    assert (target / "memory").is_dir()
    text = (target / "persona.toml").read_text(encoding="utf-8")
    assert 'name = "Nova Test"' in text
    assert "## Likes\n- tea\n- rain\n- books" in (target / "core.md").read_text(
        encoding="utf-8"
    )
    assert any("Created persona 'Nova Test'" in line for line in out)
    assert any(line.startswith("Next: Nacremancer run --persona ") for line in out)


def test_wizard_interactive_uses_defaults(tmp_path, monkeypatch):
    # Pretend local slot is free so the wizard's default path is deterministic.
    monkeypatch.setattr("scripts.setup.setup_wizard.ROOT", tmp_path)
    answers = iter(
        [
            "Mira",
            "personas/local",
            "",
            "24, curious.",
            "rain, tea",
            "",
            "",
        ]
    )
    target = tmp_path / "personas" / "local"
    code = main(
        [],
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _line: None,
    )
    assert code == 0
    assert (target / "persona.toml").is_file()
    assert (target / "core.md").is_file()
    assert 'name = "Mira"' in (target / "persona.toml").read_text(encoding="utf-8")
