# Companion pipeline: reply · playback · notice

How one turn flows through the runtime, who owns each thread, the measurements
that shaped it, and the seams left open for later work. Read this before changing
`nacremancer/runtime/companion.py`, `nacremancer/voice/reply.py`, `nacremancer/nacremancer/voice/playback.py`,
`nacremancer/system_one/notice.py`, or `nacremancer/system_one/notice_worker.py`.

## The turn invariant

A turn **generates first, persists second, then fans out** — the next `You:`
appears the moment the LLM stream ends, not when the audio finishes.

```
input("You:")                       main thread
  respond()                          trim · add_user · build prompt
    speak()  ── returns at ──▶ LLM stream end (produce() done)
    add_assistant(reply)
  _update_states()                  snapshot dialogue → enqueue _NoticeJob
  loop back to input()              ▸ audio + notice run in the background
```

The reordering that matters: `add_assistant()` now happens **before** playback
ends, so the next turn's prompt already carries the reply. Generation for turn
N+1, playback for turn N, and notice for turn N may all overlap.

## Threads and ownership

| Thread           | Started per | Owns                                                      | Notes                                                                      |
| ---------------- | ----------- | --------------------------------------------------------- | -------------------------------------------------------------------------- |
| main             | process     | `input()`, `respond()`, `add_user`/`add_assistant`/`trim` | the only writer of the message window                                      |
| `produce`        | turn        | LLM stream → guarded sentences on `text_q`                | sets/clears `_chat_idle`; always ends with `text_q.put(None)`              |
| `synthesize`     | turn        | kev `analyze` + TTS → this turn's `audio_q`               | serialized across turns by `_tts_lock` (one FishAudio client)              |
| `PlaybackWorker` | process     | the single `ffplay`                                       | plays registered turns FIFO, one player per turn                           |
| `notice` worker  | process     | runs `notice()` jobs FIFO                                 | snapshots new_turn + history on main; reads live scene/relationship on run |
| notice lanes     | job         | `ThreadPoolExecutor(max_workers=NOTICE_MAX_WORKERS)`      | default 1 (see model caveat)                                               |

State safety:

- `Session` guards scene read/write and mutations with one `RLock`. `messages`
  is main-thread only (the worker never reads history — it gets a frozen copy of
  the turn boundary: `new_turn` is the extraction target, `history` is context).
- Memory/Relationship stores open with `check_same_thread=False` + `busy_timeout`;
  `sqlite3.threadsafety == 3` (serialized) makes the shared connection safe.

## Module map

Full map and interface contract: `docs/architecture/companion-module-map.md`.

- `chat.py` — terminal loop + `main()` only.
- `nacremancer/runtime/companion.py` — `Companion` (composition root, turn orchestration, teardown).
- `nacremancer/voice/reply.py` — `Speaker` (LLM stream → guard → TTS → playback; `_tts_lock`, resume loop).
- `nacremancer/system_one/notice_worker.py` — `NoticeWorker` (queue, thread, `chat_idle` gate, drain).
- `nacremancer/session/continuity.py` — session continuity load/save.
- `nacremancer/nacremancer/voice/playback.py` — `PlaybackWorker` (single player, ordered turns, lazy open).
- `nacremancer/system_one/notice.py` — `Context.from_turns`, `notice(max_workers, before_lane)`.
- `nacremancer/session/session.py` — the `RLock`, `turns` property.
- `nacremancer/memory/store.py`, `nacremancer/legacy/relationship_store.py` — cross-thread connection.

## Measured facts (2026-12-08, `my-rocinante`)

The reply and notice's memory/nacremancer/session/relationship all hit **one** model
(`my-rocinante`); only the memory score gate and `analyze` use `kev:0.8b-mxfp8`.
The server has `OLLAMA_NUM_PARALLEL=2`.

- Ollama serves concurrent requests: 4 simultaneous short chats all returned in
  0.15–0.61s.
- Chat and notice share one loaded model but issue **independent stateless
  requests**: neither cancels the other, and with `NUM_PARALLEL=2` two are
  resident at once. Overlap costs latency, not correctness — there is no shared
  model state to corrupt and no "interrupt" of an in-flight notice call.
- But long notice requests starve the reply. Reply first-token latency:
  **0.15s idle → ~2.4s with 1 notice request in flight → ~6.9s with 3**.
- Parallel notice on the real prompts: 9.0s → 5.6s (~1.6x) — good throughput,
  but it is what saturated the model above.
- Memory self-gate (LLM abstain, no kev gate): precision 0.94 / recall 0.89.
  The kev gate is 1.00 / 0.89. That measurement predates the current-turn-only
  boundary. Memory now self-gates on the current-turn-only prompt and returns
  abstain/new/known/contradict; the standalone memory score gate is bypassed by
  default (kept for custom states, scoped to `new_turn`), because the old
  window-wide gate kept passing stale facts.

**Decision.** Notice defaults to one model call at a time
(`NACRE_NOTICE_MAX_WORKERS=1`) and yields to the reply between lanes (`before_lane`
waits on `_chat_idle`). So notice never _starts_ a call while the reply is
generating; worst case the reply waits for one in-flight notice request.

### First-token latency is prompt prefill, not the model

A 12-turn session (`logs/ani-61833-20261208-032844.log`, `num_ctx=4096`) had
first-sentence latency drift 1.9 s → 18.2 s. The reply itself was not slower —
`prompt_eval_duration` accounted for essentially all of it and scaled with the
_whole_ prompt every turn, i.e. the KV prefix was never reused:

| turn | prompt tokens | prefill | ms/token |
| ---: | ------------: | ------: | -------: |
|    1 |          1351 |   1.66s |     1.23 |
|    5 |          2457 |   7.65s |     3.11 |
|    9 |          3086 |  12.71s |     4.12 |
|   10 |          3594 |  17.39s |     4.84 |

Cause: `inject_relationship_context` fused the relationship block into the
**earliest** assistant turn. The record changed on 10 of 11 turns, and a change
there invalidates every token after it. The block now rides the **latest**
assistant turn — the same tail `inject_recall` already rewrites every turn — so a
change re-prefills the tail only. (A/B on the real model: early carrier
re-prefilled the full 1.3k-token prompt 3/3 rounds at ~4.3 s; tail carrier served
the same prompt in ~2.4 s, or from cache. Ollama's two `NUM_PARALLEL` slots make
single-sample numbers noisy — trust the per-turn scaling in a real log.)

Prompt size is also close to the ceiling: turn 10 reached 3594 of `num_ctx=4096`,
so a few more turns without a trim would truncate context. Trimming is the only
remaining prefix breaker (it drops messages from the front; the amortized
high-water policy in `nacremancer/session/history.py` keeps that rare).

## Seams left open

1. **Barge-in / interrupt.** `PlaybackWorker` + the per-turn `audio_q` are the
   seam: to interrupt, drop the current turn's queue and signal `synthesize` to
   stop its TTS stream (close the ws). Not implemented; today audio queues.
2. **Notice throughput.** To run notice lanes in parallel without starving the
   reply, raise `OLLAMA_NUM_PARALLEL` (e.g. ≥4) and set
   `NACRE_NOTICE_MAX_WORKERS` to `N-1`, or give notice a smaller model.
3. **Audio backlog.** Replies play strictly in turn order with no cap; rapid
   turns buffer in memory. A cap belongs here if bursts matter.
4. **Notice starvation under fast chat.** The yield gate means a rapid back-and-
   forth can starve notice until the user pauses. Exit drains unthrottled
   (`_notice_draining`) so the last turns still persist. Scene/memory therefore
   _lag_, never corrupt.
5. **Session continuity** writes the last scene + summary to memory topics; see
   `nacremancer/session/summary.py` and `nacremancer/session/opening.py`.

## Gotchas

- Running notice model calls concurrently with the reply on the shared model
  without reserving a slot is what caused the 0.15s→6.9s regression.
- `Player.close()` must tolerate a dead `ffplay` (`BrokenPipeError`) or it kills
  the playback worker and every later turn goes silent.
- `produce()` must always `text_q.put(None)` (in `finally`) or `synthesize` blocks
  forever.
- Notice reads the _live_ scene/relationship when it runs, but the dialogue from
  a frozen snapshot — that is deliberate, so a later turn can't leak into an
  earlier notice while notices still see each other's writes.
