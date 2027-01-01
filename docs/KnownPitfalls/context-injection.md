# Context Injection

Recall and relationship state must be carried **inside** an existing message,
never as their own turn. Where you attach them decides the prefix cache.

---

## 8. Injected blocks cannot be a standalone mid-conversation message

**Wrong idea**: insert recalled memories or relationship state as their own
`system`/`user`/`assistant` message in the middle of the history so it is a
"dedicated section" (HTTP 400).

**Why it breaks**: the chat template (see the `template` from `/api/show`)
enforces strict `user`/`assistant` alternation after an _optional initial_
`system` message and raises on any other role. A mid-list section has no valid
slot — it would put two `user` or two `assistant` turns in a row (HTTP 400),
and a `system` message after `messages[0]` is rejected. Ending the prompt on an
`assistant` turn also yields **empty** output (no generation slot).

**What works** (`runtime.recall_context.inject_recall`, ticket #12): carry the
recall + working-state blocks as a clearly delimited `<recalled_context>` /
`<session_state>` section appended to an existing `assistant` turn, before the
current `user` message. This keeps memories out of user speech (§7), leaves the
persona seed and every real user turn byte-for-byte untouched (so persisted
history stays a stable prefix of the prompt across turns), and keeps alternation
valid.

---

## 9. Put a **changing** block on the latest assistant turn (the volatile tail)

**Wrong idea**: put a block that changes often (relationship state, recall) on
the _earliest_ assistant turn, on the theory that a stable position keeps the
prompt append-only so the prefix cache is reused.

**Why it breaks**: that only holds while the block stays constant. The
relationship record changes on almost every turn (10 of 11 turns in one
measured session). A change in the _first_ assistant turn invalidates every
token after it, so the whole prompt re-prefills each turn.

**Measured** (`my-rocinante`, `num_ctx=4096`, growing 12-turn session): prefill
climbed from 1.66 s / 1351 tokens on turn 1 to 17.39 s / 3594 tokens on turn 10,
i.e. the prefix was never reused; reply first-sentence latency drifted 1.9 s →
18.2 s. A/B on the real model: early carrier re-prefilled the full 1.3k-token
prompt 3/3 rounds at ~4.3 s; tail carrier served the same prompt in ~2.4 s or
from cache. (An earlier measurement of ~0.17 s vs ~1.0 s for earliest vs latest
held only for a _stable_ block; it does not apply to a block that changes per
turn.)

**What works** (`relationship.render.inject_relationship_context`): fuse the
block into the **latest** assistant turn — the one immediately before the
current user message — via `_latest_assistant_index`, and **skip injection when
there is no assistant slot** (e.g. the very first user turn). This is the same
volatile tail `runtime.recall_context.inject_recall` already uses; a change
re-prefills the tail only, and because recall rewrites that message every turn
the move adds no new re-prefill. Never touch `messages[0]` (the persona seed,
§1).

**Opening turn (issue #33)**: because there is no assistant slot, the opening
greeting gets **no** relationship context, and the model tends to narrate a
scene or invent a shared past when told to open. Do not fix this by pushing the
no-record block into the seed tail: measured at `temperature=0.8`, that made
narration **worse** (the relationship wording primed a meeting story). The fix
is the persona seed's `Output format (always)` section — speak only the words
Ani says, no asterisks, no scene, no invented past — plus a concrete example of
the acceptable shape. Re-measure with `scripts/eval/eval_fresh_opening.py`, which
builds the real opening prompt via `session.opening.build_opening_seed`.

**Cost**: a changing block re-prefills the carrier turn and everything after it
once per turn; on the latest assistant turn that tail is the smallest it can be,
and shared with recall's already-rewritten turn.

**Measure** with `scripts/eval/measure_relationship_prompt_eval.py` (`latest_assistant`
vs `stable_first_assistant` layouts). It builds the prompt through the real
injector and prints `prompt_eval_count` / `prompt_eval_duration` per turn; a
reused prefix shows a flat `prompt_eval_duration` while `prompt_eval_count`
grows.
