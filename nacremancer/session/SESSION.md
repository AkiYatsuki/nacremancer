Manages context, scenes. What user said and what ani said. This is to govern the runtime context window of Ani.

# interfaces

## in

- user input (stt record) — appended to both the window and the full transcript
- update scene — write the current scene snapshot (`.update_scene()`), called by
  `notice.SessionState` after its gate decides the scene changed

## out

- **window** — the growing, batch-trimmed message list the LLM sees (`.messages`)
- **last-n rounds** — display / memory / scene view, not the prompt (`.context(n)`)
- **current scene** — snapshot for System One (`.scene()`)

## lifetime

- `.transcript` is the full append-only record (seed included); it is never
  trimmed, so extraction/memory can read the whole conversation.
- `.reset()` releases the window **and** the transcript at a session boundary,
  so history does not have to live until process exit.
- Dialogue is **in-memory only** — there is no on-disk dialogue record yet
  (`save dialogue record` is not implemented; `Memory` stores distilled facts).
- Continuity across sessions: `session/continuity.py` writes the final scene and a model
  summary into `Memory` (`topic=session_scene` / `topic=session_summary`) at the
  session boundary, and reads the latest pair back into the opening seed.
  `session/summary.py` builds/parses the summary prompt; it does not import
  memory (data flows `session -> memory`).

# Components

## scene

Scene means a snapshot of what is going on **now**.

includes:

- who am I talking to — passed separately as `with_whom` today, **not** in `SceneContext` yet
- abstract of what's happening — currently a static `scene_description` plus `{time, turns}`

Will be injected to system one:

- in `feel.py` to infer the emotion and vibe
- in `notice.py` to decide whether it should be modified.

## history

Context record. with automatic in.

output is when session finishes, a memory model will check the history and compare it with memory(recorded during that session), and summarize to write back to memory as memory entries.

## session

我不知道这个是干什么的. 除了给出最近几条context, 这个甚至可以用history给出. 那么这个文件还有没有存在的必要呢?
