# 2. Never let the prompt start with two consecutive `user` messages

**Wrong idea**: build a prompt window as `[seed, *recent]` where `seed` is
`role=user` and `recent` also starts with a `user` turn.

**Why it breaks**: the chat template *enforces* alternation and raises on
violation. A probe with `[{user:"a"}, {user:"b"}]` returns HTTP 400:

```
After the optional system message, conversation roles must alternate
user/assistant/user/assistant/...
```

**Rule**: any window that re-prepends the user seed must start its tail at an
`assistant` turn, exactly like `session.history.trim_history` already does.
Do not hand-build `[seed, *slice]` without that alignment.
