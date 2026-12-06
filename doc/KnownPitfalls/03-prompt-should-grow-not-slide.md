# 3. A **sliding** window defeats the prefix cache; a **growing** one does not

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
prefix shrinks to just the seed — the same failure as #1, just smaller.

**Rule**: what the LLM sees should **grow** (append-only) between trims, not
slide. Keep the batch high-water/low-water trimming (`MAX_HISTORY_MESSAGES`,
`HIGH_WATER_MESSAGES`) so a trim happens rarely, and when it does, trim as a
suffix starting at an assistant turn.
