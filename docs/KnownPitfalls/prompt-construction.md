# Prompt Construction

How to assemble `messages[]` so the model accepts the prompt and keeps its
prefix cache warm. Runtime: `ollama 0.40.21`, `my-rocinante` (llama, 12.2B,
Q4_K_M, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0`).

---

## 1. Persona seed must be `messages[0]` as a **user** message, not `system`

**Wrong idea**: put the persona in `messages[0]` with `role="system"` and
prepend it every turn.

**Why it breaks**: this model's GGUF chat template, when the first message is
`system`, injects that system block into **the last user message**:

```
[INST] {system}\n\n{last_user} [/INST]
```

The system text therefore moves to a new position every turn, so the prompt
token prefix changes at the seed position, and the KV/prefix cache misses.
Separately the system text is prepended with a newline before the user, which
shifts the whole prompt from its first token.

**Measured** (same growing conversation, `keep_alive=600s`, warm model):

| turn | seed = user[0] (current) `prompt_eval` | seed = system[0] `prompt_eval` |
| ---- | -------------------------------------- | ------------------------------ |
| t1   | 0.056 s                                | 0.098 s                        |
| t2   | 0.151 s                                | **2.209 s**                    |
| t3   | 0.148 s                                | **2.210 s**                    |

Current approach stays ~0.15 s per turn (cache hit, only the delta prefills).
The system approach pays a full re-prefill (~2.2 s) on **every** turn after t1.

**Rule**: keep the persona in `messages[0]` as a `user` message. Never inject it
through `system`.

---

## 2. Never let the prompt start with two consecutive `user` messages

**Wrong idea**: build a prompt window as `[seed, *recent]` where `seed` is
`role=user` and `recent` also starts with a `user` turn.

**Why it breaks**: the chat template _enforces_ alternation and raises on
violation. A probe with `[{user:"a"}, {user:"b"}]` returns HTTP 400:

```
After the optional system message, conversation roles must alternate
user/assistant/user/assistant/...
```

**Rule**: any window that re-prepends the user seed must start its tail at an
`assistant` turn, exactly like `session.history.trim_history` already does.
Do not hand-build `[seed, *slice]` without that alignment.

---

## 6. `scene` for `feel.analyze` is a scene description, not history

`nacremancer.system_one.feel.analyze(scene, utterance)` sends:

```python
state={"scene": scene, "context": {}, "current utterance": utterance}
```

- `SystemOneContent = str | dict | list` — `scene` is opaque text/JSON, there is
  no schema and no "last N turns" requirement.
- The current `SCENE` is one sentence describing who/where/when.

So System One's scene is a small **objective context** (who/where/when), fed one
utterance at a time. Do **not** reuse the LLM's conversation window as the scene
— it is a different data flow. `context` inside the system-one state is populated
by the model API, currently empty.

---

## 7. Distinguish persona (character card) from scene (objective situation)

Both currently live hardcoded in `chat.py` and both mention Ani, which hides the
difference:

- persona `core.md` → identity/character; `prompts/chat-mode.md` (or persona `chat-mode.md`) → chat output contract; `prompts/dream-mode.md` (or persona `dream-mode.md`) → dream cognition contract.
- `SCENE` → **objective scene**, input to System One.

They belong to different modules with different owners. Keep them separate.
