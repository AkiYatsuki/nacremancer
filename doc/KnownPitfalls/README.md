# Known Pitfalls

Hard-won facts about the runtime that are easy to get wrong. Each entry is
backed by a measurement or a probe against the actual model, not by assumption.

Runtime: `ollama 0.40.21`, model `my-rocinante` (llama, 12.2B, Q4_K_M,
`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0`).

Each pitfall lives in its own file under this folder.

---

## 1. Persona seed must be `messages[0]` as a **user** message, not `system`

→ [`01-persona-seed-is-user.md`](01-persona-seed-is-user.md)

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

→ [`02-no-consecutive-user-turns.md`](02-no-consecutive-user-turns.md)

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

## 3. A **sliding** window defeats the prefix cache; a **growing** one does not

→ [`03-prompt-should-grow-not-slide.md`](03-prompt-should-grow-not-slide.md)

**Wrong idea**: "keep the last 3 rounds" implemented as a fixed-size sliding
window passed to the LLM each turn.

**Measured** (seed + last-4 window, window advanced by one message each turn):

| window state                     | prompt_eval |
| -------------------------------- | ----------- |
| first window (cold position)     | 0.210 s     |
| window advanced, same size       | 0.053 s     |
| window advanced again, same size | 0.053 s     |

Within the same window _shape_ the cache still hits because the leading tokens
(seed + oldest kept) stay identical; but the moment the window scrolls the
oldest round out, the token right after the seed changes, and the reusable
prefix shrinks to just the seed — the same failure as #1, just smaller.

**Rule**: what the LLM sees should **grow** (append-only) between trims, not
slide. Keep the batch high-water/low-water trimming (`MAX_HISTORY_MESSAGES`,
`HIGH_WATER_MESSAGES`) so a trim happens rarely, and when it does, trim as a
suffix starting at an assistant turn.

---

## 4. `Session.context()` is a dead path — the loop passes `session.messages`

→ [`04-session-context-is-dead-path.md`](04-session-context-is-dead-path.md)

`chat.py` feeds `speak(session.messages)`, not `session.context(...)`, and
nothing else calls `context()`. Any change to `context()` today has zero effect
on the runtime, but it looks like the LLM-history interface. Treat it with care:

- If `context()` is meant to be the LLM prompt, it must return **the full
  growing history** (cache-safe), not a 3-round slice.
- "3 rounds" from `SESSION.md` is a **display / memory / scene** view, not the
  prompt. Give that its own method rather than reusing `context()`.

---

## 5. `SESSION.md` says "3 rounds" but the code keeps ~6

→ [`05-rounds-doc-vs-code.md`](05-rounds-doc-vs-code.md)

`SESSION.md` lists out: "get context by 3 rounds". The code keeps up to
`HIGH_WATER_MESSAGES = 18` messages (~9 user turns) and trims back to `12`
(~6 rounds). The doc/interface contract and the implementation already disagree;
decide the actual contract before building memory on top of it.

---

## 6. `scene` for `feel.analyze` is a scene description, not history

→ [`06-scene-is-not-history.md`](06-scene-is-not-history.md)

`brain.system_one.feel.analyze(scene, utterance)` sends:

```python
state={"scene": scene, "context": {}, "current utterance": utterance}
```

- `SystemOneContent = str | dict | list` — `scene` is opaque text/JSON, there is
  no schema and no "last N turns" requirement.
- The current `SCENE` is one sentence:
  `"You are Ani, a 22-year-old goth girlfriend, talking with user"`.

So System One's scene is a small **objective context** (who/where/when), fed one
utterance at a time. Do **not** reuse the LLM's conversation window as the scene
— it is a different data flow. `context` inside the system-one state is populated
by the model API, currently empty.

---

## 7. Distinguish persona (character card) from scene (objective situation)

→ [`07-persona-vs-scene.md`](07-persona-vs-scene.md)

Both currently live hardcoded in `chat.py` and both mention Ani, which hides the
difference:

- `persona/persona.md` → **character card**, seed for the conversation LLM.
- `SCENE` → **objective scene**, input to System One.

They belong to different modules with different owners. Keep them separate.

---

## 8. Recall cannot be a standalone mid-conversation message

→ [`08-recall-cannot-be-standalone.md`](08-recall-cannot-be-standalone.md)

**Wrong idea**: insert recalled memories as their own `system`/`user`/`assistant`
message in the middle of the history so it is a "dedicated section".

**Why it breaks**: the chat template (see the `template` from `/api/show`)
enforces strict `user`/`assistant` alternation after an _optional initial_
`system` message and raises on any other role. A mid-list section has no valid
slot — it would put two `user` or two `assistant` turns in a row (HTTP 400),
and a `system` message after `messages[0]` is rejected. Ending the prompt on an
`assistant` turn also yields **empty** output (no generation slot).

**What works** (`brain.memory.context.inject_recall`, ticket #12): carry the
recall + working-state blocks as a clearly delimited `<recalled_context>` /
`<session_state>` section appended to the most recent `assistant` turn, right
before the current `user` message. This keeps memories out of user speech
(§7), leaves the persona seed and every real user turn byte-for-byte untouched
(so persisted history stays a stable prefix of the prompt across turns), keeps
alternation valid, and still ends on the user turn. The only cost is that the
re-prefilled tail after a cache hit is ~one recent turn (bounded and flat), not
zero — unavoidable while the recall is transient.

**Measure** with `python scripts/measure_prompt_eval.py` (see §1 for the method).
It runs the real model, builds the prompt through `inject_recall`, and prints
`prompt_eval_count` / `prompt_eval_duration` per turn; a reused prefix shows a
flat `prompt_eval_duration` while `prompt_eval_count` grows.

---

## Quick reference

| Concern           | Do                                 | Don't                   |
| ----------------- | ---------------------------------- | ----------------------- |
| Persona injection | `messages[0]` = `user`             | `role=system`           |
| Prompt shape      | append-only (grow)                 | sliding window          |
| Window tail start | at an `assistant` turn             | at `user` after seed    |
| LLM history       | full `messages`                    | `context(3)` slice      |
| `feel` scene      | short objective description        | the conversation window |
| Trimming          | rare, batch, suffix-from-assistant | every turn              |
