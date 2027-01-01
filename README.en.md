# Nacremancer

[中文](README.md) | English

A pluggable-persona companion runtime skeleton: conversation, long-term memory, relationship modeling, session continuity, and dreaming — all built around one replaceable persona profile.

## Quick Start

Requirements: Python 3.14. Dependencies are managed with `uv` (a plain virtualenv also works).

```sh
uv sync
source .venv/bin/activate   # puts the Nacremancer command on PATH

# Run a persona (defaults to personas/ani/; falls back to personas/example/)
Nacremancer run --persona ani

# Ephemeral session: still reads memory/relationship context, writes no long-term state
Nacremancer run --persona ani --ephemeral

# Without activating the venv
uv run Nacremancer run --persona ani
```

`chat.py` remains the low-level debug entrypoint; daily use goes through `Nacremancer run`.

Configure models and providers in `nacremancer/config.py`; put secrets in `.env` (gitignored).

## Bring Your Own Persona

Persona profiles are separate from the engine. You only need to provide a character profile; the engine supplies the generic chat/dreaming contracts.

### Quick Creation (Setup Wizard)

Run the interactive wizard and answer a few prompts (name, brief identity, likes, etc.):

```sh
uv run python scripts/setup/setup_wizard.py
```

It creates a full persona directory under `personas/<name>/`: `persona.toml`, `core.md`, `prompts/` (editable chat/dream contracts), and `memory/` (isolated stores for this persona), then prints the next command to run.
Non-interactive mode is also available:

```sh
uv run python scripts/setup/setup_wizard.py --non-interactive \
  --name Mira --path personas/mira --identity "24, curious and calm."
```

### Multiple Personas

Each persona is a sibling directory under `personas/` (all gitignored), such as `personas/ani/`, `personas/mira/`, and `personas/atlas/`. Each owns its identity files, prompts, and memory. Select one with `--persona` (path or bare name) or `NACRE_PERSONA`:

```sh
Nacremancer run --persona ani
Nacremancer run --persona mira
```

Memory and relationship databases are isolated per persona under `<persona>/memory/`:

- `<persona>/memory/memory.sqlite3`
- `<persona>/memory/relationship.sqlite3`

### Resolution Order

1. CLI `--persona PATH` (or an explicit `persona.load_persona(path)` call; a bare name `ani` resolves to `personas/ani`)
2. Environment variable `NACRE_PERSONA=/path/to/persona`
3. `personas/ani/` inside the repo (local private persona, gitignored)
4. `personas/local/` (legacy slot kept for backwards compatibility)
5. `personas/example/` (minimal skeleton shipped with the repo)

### Directory Format (Recommended)

Copy `personas/example/` and edit it (or use the wizard):

```sh
cp -r personas/example personas/ani
```

```
personas/ani/
  persona.toml          # optional: name / scene
  core.md               # required: character identity and profile (persona.md also accepted)
  prompts/
    chat-mode.md        # optional: this persona's chat output contract
    dream-mode.md       # optional: this persona's dream cognition contract
  memory/
    memory.sqlite3      # this persona's memory store (created/read at runtime)
    relationship.sqlite3# this persona's relationship store (created/read at runtime)
```

Legacy flat prompt files (`chat-mode.md` / `dream-mode.md` in the persona root) still work, but `prompts/` is preferred.

Example `persona.toml`:

```toml
name = "Nova"
scene = "You are Nova, talking with the user"
```

- `name` is injected into every engine prompt (terminal speaker prefix, summary, notice, relationship rendering, relationship extraction, dream mode, etc.).
- If `scene` is omitted it defaults to `You are {name}, talking with the user`.
- If `prompts/chat-mode.md` / `prompts/dream-mode.md` are omitted, the generic defaults in the repo-level `prompts/` are used; persona-specific speaking style belongs in that persona's `prompts/`.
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
| `nacremancer/` | All runtime code (single import root): `runtime/`, `session/`, `memory/`, `system_one/`, `language/`, `relationship/`, `voice/`, `person_profile.py`, `config.py`, `persona.py`, `cli.py`, `chat.py` |
| `cli.py` / `chat.py` | Thin root launchers (implementations live in `nacremancer/cli.py` and `nacremancer/chat.py`) |
| `prompts/` | Generic chat/dream default contracts + extraction rule |
| `personas/example/` | Minimal example persona (public skeleton) |
| `personas/ani/` | Local private persona: profile + `prompts/` + `memory/` (gitignored) |
| `scripts/` | Evaluation/migration/visualization/setup scripts (`scripts/check` = import check + doc link check + full pytest) |

## Tests

```sh
scripts/check
```

Tests use only temporary directories and the example persona; they never read or write any real persona's `memory/` directory and do not depend on the private `personas/ani/` directory.
