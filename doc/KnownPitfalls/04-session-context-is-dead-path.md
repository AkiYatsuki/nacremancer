# 4. `Session.context()` is a dead path — the loop passes `session.messages`

`chat.py` feeds `speak(session.messages)`, not `session.context(...)`, and
nothing else calls `context()`. Any change to `context()` today has zero effect
on the runtime, but it looks like the LLM-history interface. Treat it with care:

- If `context()` is meant to be the LLM prompt, it must return **the full
  growing history** (cache-safe), not a 3-round slice.
- "3 rounds" from `SESSION.md` is a **display / memory / scene** view, not the
  prompt. Give that its own method rather than reusing `context()`.
