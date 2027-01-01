# Dreaming model capability

Hard-won facts about the Dream action loop (`nacremancer/memory/dreaming.py`,
`scripts/ops/dream_init.py`). Measured 2026-12-23; full data in
`docs/rocrocinante-dream-loop-report.md`.

## 1. Dreaming needs a reasoning model; Ani Chat keeps `my-rocinante`

The Dream loop is a multi-step `Action JSON → ActionResult → next Action`
cycle. `my-rocinante` (Rocinante-X-12B-v1, Q4_K_M) fails that loop even with
the correct chat template and correct message encoding, so it stays on chat and
Dreaming runs on `deepseek-ai/DeepSeek-V4.1-Flash` via SiliconFlow.

Fixed Batch A (408 exam / physics→CS seed, same prompt, budget, schema):

| Observation              | my-rocinante (2 runs)                       | DeepSeek-V4.1-Flash (2 runs) |
| ------------------------ | ------------------------------------------- | ---------------------------- |
| Unseen inspect           | 0 (re-searched seed; inspected seed itself) | 1 unseen node each run       |
| Multi-source association | 0 (Run 1 made 1 single-source)              | 2/2 and 3/3 multi-source     |
| Repeated action          | 2/2 runs (2 duplicates each)                | 0                            |
| Recovery from error      | none: retried the same action after error   | n/a (0 errors)               |
| UUID hallucination       | 0 (only seed ids used)                      | 0                            |
| Proactive `finish`       | 0/2 (all `no_progress`)                     | 2/2                          |

Route: `nacremancer/config.py` `DREAM_BACKEND = "siliconflow"`, `DREAM_LLM =
"deepseek-ai/DeepSeek-V4.1-Flash"`, `LLM = "my-rocinante"` unchanged.
`Dreamer(model=...)` keeps the model injectable. Chat and Dream share the active
persona core, its dream contract (`prompts/dream-mode.md` or persona override),
the memory graph, node/edge schema and the action
executor.

## 2. `TEMPLATE {{ .Prompt }}` in the Modelfile is not a broken template

`ollama show --modelfile my-rocinante` prints `TEMPLATE {{ .Prompt }}`, but this
is just how Ollama renders a GGUF's built-in template. `/api/show` reports
`template_source=gguf_chat_template`, and the GGUF's
`tokenizer.chat_template` is the real Tekken/Mistral `[INST]` template. Do not
create a `my-rocinante-dream-test` variant to "fix" the template. (Measured on
`TheDrummer_Rocinante-X-12B-v1-Q4_K_M.gguf`, Ollama 0.40.21.)

## 3. `ActionResult` as a `user` message is the right protocol here

`system → user(seed) → assistant(Action JSON) → user(ActionResult) → ...`
renders and validates correctly; every model turn parsed as a valid Action
structure. The failure is semantic (action choice, stopping), not encoding.

Native tool protocol does not help: the model does not emit `tool_calls`
(returns plain JSON `content`), the Ollama Python client strips `tool_call_id`,
and when the JSON action is re-encoded as an assistant `tool_call` + `role=tool`
result, the model drops the JSON contract and writes prose (`invalid`). Keep
protocol A.

## 4. `ChatDreamModel` is a transport-agnostic adapter, not an Ollama client

The class name no longer implies Ollama. `build_dream_model()` under
`DREAM_BACKEND=siliconflow` returns `ChatDreamModel(chat_fn=OpenAICompatChat(...),
model="deepseek-ai/DeepSeek-V4.1-Flash")` with `base_url=https://api.siliconflow.cn/v1`.
`ChatDreamModel.decide` calls the injected `self._chat` directly; `OpenAICompatChat`
raises on HTTP errors and the `Dreamer` records error/`no_progress`. There is no
silent fallback to a local model.
