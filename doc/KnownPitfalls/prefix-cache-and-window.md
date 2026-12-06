# Prefix Cache and Window Shape

The prompt grows every turn; how you shape it decides whether the model reuses
its KV/prefix cache. A cache hit shows as a flat `prompt_eval_duration` while
`prompt_eval_count` grows.

---

## 3. A **sliding** window defeats the prefix cache; a **growing** one does not

**Wrong idea**: "keep the last 3 rounds" implemented as a fixed-size sliding
window passed to the LLM each turn.

**Measured** (seed + last-4 window, window advanced by one message each turn):

| window state                       | prompt_eval |
|------------------------------------|-------------|
| first window (cold position)       | 0.210 s     |
| window advanced, same size         | 0.053 s     |
| window advanced again, same size   | 0.053 s     |

Within the same window *shape* the cache still hits because the leading tokens
(seed + oldest kept) stay identical; but the moment the window scrolls the
oldest round out, the token right after the seed changes, and the reusable
prefix shrinks to just the seed — the same failure as §1, just smaller.

**Rule**: what the LLM sees should **grow** (append-only) between trims, not
slide. Keep the batch high-water/low-water trimming (`MAX_HISTORY_MESSAGES`,
`HIGH_WATER_MESSAGES`) so a trim happens rarely, and when it does, trim as a
suffix starting at an assistant turn.

---

## 4. `Session.context()` is a dead path — the loop passes `session.messages`

`chat.py` feeds `speak(session.messages)`, not `session.context(...)`, and
nothing else calls `context()`. Any change to `context()` today has zero effect
on the runtime, but it looks like the LLM-history interface. Treat it with care:

- If `context()` is meant to be the LLM prompt, it must return **the full
  growing history** (cache-safe), not a 3-round slice.
- "3 rounds" from `SESSION.md` is a **display / memory / scene** view, not the
  prompt. Give that its own method rather than reusing `context()`.

---

## 5. `SESSION.md` says "3 rounds" but the code keeps ~6

`SESSION.md` lists out: "get context by 3 rounds". The code keeps up to
`HIGH_WATER_MESSAGES = 18` messages (~9 user turns) and trims back to `12`
(~6 rounds). The doc/interface contract and the implementation already disagree;
decide the actual contract before building memory on top of it.
