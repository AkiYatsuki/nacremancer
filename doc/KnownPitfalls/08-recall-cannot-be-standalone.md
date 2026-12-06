# 8. Recall cannot be a standalone mid-conversation message

**Wrong idea**: insert recalled memories as their own `system`/`user`/`assistant`
message in the middle of the history so it is a "dedicated section".

**Why it breaks**: the chat template (see the `template` from `/api/show`)
enforces strict `user`/`assistant` alternation after an *optional initial*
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

**Measure** with `python scripts/measure_prompt_eval.py` (see #1 for the method).
It runs the real model, builds the prompt through `inject_recall`, and prints
`prompt_eval_count` / `prompt_eval_duration` per turn; a reused prefix shows a
flat `prompt_eval_duration` while `prompt_eval_count` grows.
