# Known Pitfalls

Hard-won facts about the runtime that are easy to get wrong. Each entry is
backed by a measurement or a probe against the actual model, not by assumption.

Runtime: `ollama 0.40.21`, model `my-rocinante` (llama, 12.2B, Q4_K_M,
`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0`).

## Index

| File                                                       | Theme                                | Covers                                                                                                                                                    |
| ---------------------------------------------------------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`prompt-construction.md`](prompt-construction.md)         | How to assemble `messages[]`         | §1 seed is a `user` message · §2 no two consecutive `user` · §6 `scene` ≠ history · §7 persona vs scene                                                   |
| [`prefix-cache-and-window.md`](prefix-cache-and-window.md) | Growing vs sliding the prompt        | §3 grow, don't slide · §4 `Session.context()` is a dead path · §5 "3 rounds" doc vs code                                                                  |
| [`context-injection.md`](context-injection.md)             | Carrying recall / relationship state | §8 no standalone injected turn · §9 changing blocks ride the latest assistant turn                                                                        |
| [`memory-extraction.md`](memory-extraction.md)             | Self-contained facts & attribution   | resolve clear pronouns · don't guess ambiguous subjects · speaker ≠ subject                                                                               |
| [`dreaming-loop.md`](dreaming-loop.md)                     | Dreaming loop & model capability     | §1 reasoning model, seeds start discovered, duplicate guard · §2 `TEMPLATE {{ .Prompt }}` is fine · §3 `user` ActionResult · §4 `ChatDreamModel` ≠ Ollama |

## Quick reference

| Concern            | Do                                           | Don't                                              |
| ------------------ | -------------------------------------------- | -------------------------------------------------- |
| Persona injection  | `messages[0]` = `user`                       | `role=system`                                      |
| Prompt shape       | append-only (grow)                           | sliding window                                     |
| Window tail start  | at an `assistant` turn                       | at `user` after seed                               |
| LLM history        | full `messages`                              | `context(3)` slice                                 |
| `feel` scene       | short objective description                  | the conversation window                            |
| Trimming           | rare, batch, suffix-from-assistant           | every turn                                         |
| Injected blocks    | fuse into an existing turn                   | standalone message                                 |
| Injection carrier  | latest `assistant` turn (volatile tail)      | earliest `assistant` turn (only for stable blocks) |
| Dreaming model     | `DREAM_BACKEND=siliconflow` (DeepSeek Flash) | forcing `my-rocinante` through the action loop     |
| Dream ActionResult | `role=user` message                          | `role=tool` without an assistant `tool_call`       |
| Repeated action    | Python duplicate guard + `no_progress`       | trusting the model to self-correct                 |
| Seed nodes         | start in `discovered_nodes`                  | counting seed hits as search progress              |
