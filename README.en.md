# Nacremancer

[中文](README.md) | English

A pluggable-persona companion runtime skeleton: conversation, long-term memory, relationship modeling, session continuity, and dreaming — all built around one replaceable persona profile.

## Quick Start

Requirements: Python 3.14. Dependencies are managed with `uv` (a plain virtualenv also works).

```sh
uv sync

# Uses personas/local/ (local private persona) by default; falls back to personas/example/
uv run python chat.py

# Explicitly select a persona directory or single file
uv run python chat.py --persona personas/example

# Ephemeral session: still reads memory/relationship context, writes no long-term state
uv run python chat.py --ephemeral
```

Configure models and providers in `config/models.py`; put secrets in `.env` (gitignored).

## Bring Your Own Persona

Persona profiles are separate from the engine. You only need to provide a character profile; the engine supplies the generic chat/dreaming contracts.

### Quick Creation (Setup Wizard)

Run the interactive wizard and answer a few prompts (name, brief identity, likes, etc.):

```sh
uv run python scripts/setup_wizard.py
```

It writes `persona.toml` + `core.md` into `personas/local/` (the default slot) or `personas/<name>/`, then prints the next command to run.
Non-interactive mode is also available:

```sh
uv run python scripts/setup_wizard.py --non-interactive \
  --name Mira --path personas/mira --identity "24, curious and calm."
```

### Multiple Personas

`personas/local/` is just the default private slot. You can keep multiple sibling directories under `personas/` (all gitignored), such as `personas/local/`, `personas/mira/`, and `personas/atlas/`, then select one with `--persona` or `NACRE_PERSONA`:

```sh
uv run python chat.py --persona personas/mira
```

### Resolution Order

1. CLI `--persona PATH` (or an explicit `persona.load_persona(path)` call)
2. Environment variable `NACRE_PERSONA=/path/to/persona`
3. `personas/local/` inside the repo (local private persona, gitignored)
4. `personas/example/` (minimal skeleton shipped with the repo)

### Directory Format (Recommended)

Copy `personas/example/` and edit it:

```sh
cp -r personas/example personas/local
```

```
personas/local/
  persona.toml      # optional: name / scene
  core.md           # required: character identity and profile (persona.md also accepted)
  chat-mode.md      # optional: overrides prompts/chat-mode.md (chat output contract)
  dream-mode.md     # optional: overrides prompts/dream-mode.md (dream cognition contract)
```

Example `persona.toml`:

```toml
name = "Nova"
scene = "You are Nova, talking with the user"
```

- `name` is injected into every engine prompt (terminal speaker prefix, summary, notice, relationship rendering, relationship extraction, dream mode, etc.).
- If `scene` is omitted it defaults to `You are {name}, talking with the user`.
- If `chat-mode.md` / `dream-mode.md` are omitted, the generic defaults in `prompts/` are used.
- Any `{name}` placeholder in persona files or contracts is replaced with the persona's `name`.
- Relationship owner subject ids are derived from the character name (for example `Nova` → `subj_nova`), so different personas do not share relationship records.

### Single-File Format (Minimal)

You can also pass a single Markdown file:

```sh
uv run python chat.py --persona ./my-character.md
```

```md
---
name: Nova
scene: You are Nova, talking with the user
---

# Nova Character Profile

- You are Nova, 24, warm and curious.
- ...
```

Without frontmatter, the filename (minus `.md`) becomes `name`; the default chat/dream contracts are used.
For runtime chat, `messages[0]` is composed of `core.md` + `chat-mode.md`; dreaming uses `core.md` + `dream-mode.md`.

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `NACRE_PERSONA` | Persona directory or single-file path |
| `NACRE_MEMORY_WRITE` | `0/false/no/off` → ephemeral session: read-only, writes no memory/relationship/continuity records |
| `NACRE_DEBUG` / `NACRE_DEBUG_STDERR` / `NACRE_DEBUG_PATH` / `NACRE_DEBUG_DIR` | Runtime debug tracing |
| `NACRE_TIMING` | Latency timing output |
| `NACRE_RELATIONSHIP_LOG` | Relationship extraction/validation debug output |

## Repository Layout

| Path | Contents |
| --- | --- |
| `persona.py` / `prompts/` | Persona loader and generic chat/dream contracts |
| `personas/example/` | Minimal example persona (public skeleton) |
| `personas/local/` | Local private persona (gitignored) |
| `runtime/`, `session/`, `brain/`, `relationship/`, `voice/` | Runtime, session, memory/dreaming, relationship model, voice |
| `scripts/` | Evaluation and check scripts (`scripts/check` = import check + doc link check + full pytest) |

## Tests

```sh
scripts/check
```

Tests use only temporary directories and the example persona; they never read or write `data/` and do not depend on the private `personas/local/` directory.
