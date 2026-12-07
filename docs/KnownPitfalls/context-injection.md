# Context Injection

Recall and relationship state must be carried **inside** an existing message,
never as their own turn. Where you attach them decides the prefix cache.

---

## 8. Injected blocks cannot be a standalone mid-conversation message

**Wrong idea**: insert recalled memories or relationship state as their own
`system`/`user`/`assistant` message in the middle of the history so it is a
"dedicated section" (HTTP 400).

**Why it breaks**: the chat template (see the `template` from `/api/show`)
enforces strict `user`/`assistant` alternation after an *optional initial*
`system` message and raises on any other role. A mid-list section has no valid
slot — it would put two `user` or two `assistant` turns in a row (HTTP 400),
and a `system` message after `messages[0]` is rejected. Ending the prompt on an
`assistant` turn also yields **empty** output (no generation slot).

**What works** (`brain.memory.context.inject_recall`, ticket #12): carry the
recall + working-state blocks as a clearly delimited `<recalled_context>` /
`<session_state>` section appended to an existing `assistant` turn, before the
current `user` message. This keeps memories out of user speech (§7), leaves the
persona seed and every real user turn byte-for-byte untouched (so persisted
history stays a stable prefix of the prompt across turns), and keeps alternation
valid.

---

## 9. Carry injected blocks on the **earliest** assistant turn, not the latest

**Wrong idea**: append the injected block to the most recent assistant turn (or
the user tail). It is the obvious "put it right before the current turn" choice,
but it rewrites the tail of the prompt on every turn, so the cache can only reuse
the prefix up to that turn.

**Measured** (relationship context injected per turn, warm model, same growing
conversation; harness `scripts/measure_relationship_prompt_eval.py`):

| carrier position              | prompt_eval per turn |
|-------------------------------|----------------------|
| earliest `assistant` turn     | ~0.17 s (≈ baseline) |
| latest `assistant` / user tail| ~1.0 s (cache miss)  |

Attaching to the **first** assistant turn keeps the prompt append-only: token
positions after the carrier never shift, later turns only add new tokens, so the
prefix stays reusable. Attaching to the latest turn re-prefills roughly that
trailing turn every time.

**What works** (`relationship.render.inject_relationship_context`): locate the
first `assistant` turn (`_first_assistant_index`), fuse the block into it, and
**skip injection when there is no assistant slot** (e.g. the very first user
turn). Never touch `messages[0]` (the persona seed, §1).

**Opening turn (issue #33)**: because there is no assistant slot, the opening
greeting gets **no** relationship context, and the model tends to narrate a
scene or invent a shared past when told to open. Do not fix this by pushing the
no-record block into the seed tail: measured at `temperature=0.8`, that made
narration **worse** (the relationship wording primed a meeting story). The fix
is the persona seed's `Output format (always)` section — speak only the words
Ani says, no asterisks, no scene, no invented past — plus a concrete example of
the acceptable shape. Re-measure with `scripts/eval_fresh_opening.py`, which
builds the real opening prompt via `session.opening.build_opening_seed`.

**Cost**: a transient block still forces the carrier turn and the tokens after
it to re-prefill once per turn; keeping it on the earliest turn bounds that cost
to a flat ~0.17 s instead of a full trailing re-prefill.

**Measure** with `scripts/measure_relationship_prompt_eval.py`. It builds the
prompt through the real injector and prints `prompt_eval_count` /
`prompt_eval_duration` per turn; a reused prefix shows a flat
`prompt_eval_duration` while `prompt_eval_count` grows.
