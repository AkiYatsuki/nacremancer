"""Persona loading contract: directory, single file, overrides, placeholders."""

from __future__ import annotations

import pytest

from nacremancer.persona import (
    DEFAULT_PROMPTS_DIR,
    EXAMPLE_PERSONA_DIR,
    PersonaError,
    clear_cache,
    load_persona,
    persona_subject_id,
)


def test_example_persona_uses_default_contracts_with_name_substitution():
    clear_cache()
    persona = load_persona(EXAMPLE_PERSONA_DIR)
    assert persona.name == "Nova"
    assert "You are Nova" in persona.core
    assert "Write only the words Nova says out loud" in persona.chat_mode
    assert "You are Nova, alone in a private dreaming session" in persona.dream_mode
    assert "{name}" not in persona.chat_card
    assert "{name}" not in persona.dream_mode
    assert persona.scene == "You are Nova, talking with the user"
    assert persona.subject_id == "subj_nova"


def test_directory_persona_with_optional_overrides(tmp_path):
    (tmp_path / "persona.toml").write_text(
        'name = "Mira"\nscene = "You are Mira at the cafe."\n', encoding="utf-8"
    )
    (tmp_path / "core.md").write_text("# Mira\n\n- You are Mira.\n", encoding="utf-8")
    (tmp_path / "chat-mode.md").write_text(
        "Speak as {name}.\n", encoding="utf-8"
    )
    (tmp_path / "dream-mode.md").write_text(
        "{name} reflects alone.\n", encoding="utf-8"
    )

    persona = load_persona(tmp_path)
    assert persona.name == "Mira"
    assert persona.core.startswith("# Mira")
    assert persona.chat_mode == "Speak as Mira."
    assert persona.dream_mode == "Mira reflects alone."
    assert persona.scene == "You are Mira at the cafe."
    assert persona.subject_id == "subj_mira"


def test_directory_persona_needs_only_core_md(tmp_path):
    (tmp_path / "core.md").write_text("- A quiet character.\n", encoding="utf-8")

    persona = load_persona(tmp_path)
    assert persona.name == tmp_path.name
    assert persona.core == "- A quiet character."
    assert "## Output format (always)" in persona.chat_mode
    assert persona.dream_mode == load_persona(EXAMPLE_PERSONA_DIR).dream_mode.replace(
        "Nova", persona.name
    )


def test_single_file_persona_uses_frontmatter_or_stem(tmp_path):
    with_frontmatter = tmp_path / "character.md"
    with_frontmatter.write_text(
        "---\nname: Kestrel\nscene: Kestrel is waiting.\n---\n\n# Kestrel\n",
        encoding="utf-8",
    )
    persona = load_persona(with_frontmatter)
    assert persona.name == "Kestrel"
    assert persona.scene == "Kestrel is waiting."
    assert persona.core.startswith("# Kestrel")

    plain = tmp_path / "ember.md"
    plain.write_text("# Ember\n", encoding="utf-8")
    persona = load_persona(plain)
    assert persona.name == "ember"
    assert persona.scene == "You are ember, talking with the user"

    defaults = (DEFAULT_PROMPTS_DIR / "chat-mode.md").read_text(encoding="utf-8")
    assert "{name}" not in persona.chat_mode
    assert "## Output format (always)" in defaults


def test_missing_core_or_bad_path_raises(tmp_path):
    with pytest.raises(PersonaError, match="core.md"):
        load_persona(tmp_path)
    with pytest.raises(PersonaError, match="does not exist"):
        load_persona(tmp_path / "missing")


def test_subject_id_is_slugged():
    assert persona_subject_id("Ani") == "subj_ani"
    assert persona_subject_id("Nova Prime") == "subj_nova_prime"
    assert persona_subject_id("  ") == "subj_agent"


def test_prompts_subdirectory_and_memory_paths_per_persona(tmp_path):
    (tmp_path / "persona.toml").write_text('name = "Mira"\n', encoding="utf-8")
    (tmp_path / "core.md").write_text("# Mira\n", encoding="utf-8")
    (tmp_path / "chat-mode.md").write_text("legacy root prompt\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "chat-mode.md").write_text("Speak as {name}.\n", encoding="utf-8")

    persona = load_persona(tmp_path)

    assert persona.chat_mode == "Speak as Mira."
    assert persona.memory_dir == tmp_path / "memory"
    assert persona.memory_db_path == tmp_path / "memory" / "memory.sqlite3"
    assert persona.relationship_db_path == tmp_path / "memory" / "relationship.sqlite3"


def test_bare_persona_slug_resolves_under_personas(tmp_path, monkeypatch):
    import nacremancer.persona as persona_module

    (tmp_path / "personas" / "mira").mkdir(parents=True)
    (tmp_path / "personas" / "mira" / "core.md").write_text(
        '- You are Mira.\n', encoding="utf-8"
    )
    monkeypatch.setattr(persona_module, "PERSONA_ROOT", tmp_path / "personas")
    clear_cache()
    try:
        loaded = persona_module.load_persona("mira")
        assert loaded.name == "mira"
    finally:
        clear_cache()
