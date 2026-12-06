# 1. Persona seed must be `messages[0]` as a **user** message, not `system`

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
|------|----------------------------------------|--------------------------------|
| t1   | 0.056 s                                | 0.098 s                        |
| t2   | 0.151 s                                | **2.209 s**                    |
| t3   | 0.148 s                                | **2.210 s**                    |

Current approach stays ~0.15 s per turn (cache hit, only the delta prefills).
The system approach pays a full re-prefill (~2.2 s) on **every** turn after t1.

**Rule**: keep the persona in `messages[0]` as a `user` message. Never inject it
through `system`.
