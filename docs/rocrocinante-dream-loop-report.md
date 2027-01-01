# Rocinante Dream Loop 稳定性排查报告

模型：`my-rocinante`（GGUF：`TheDrummer_Rocinante-X-12B-v1-Q4_K_M.gguf`，Mistral-Nemo 12B / Tekken tokenizer）
运行环境：Ollama 0.40.21，`/api/chat`
排查日期：2026-12-23

## 结论

**Rocinante 不具备稳定运行 Dream Loop 所需的多步 Action 决策能力。**

- 模型 Template 本身正确，不是 `TEMPLATE {{ .Prompt }}` 配置错误。
- `ActionResult` 作为 `user` 消息的当前协议在编码层面正确；改用原生 Tool Result 协议（B）没有改善，反而更差。
- 正确 Template、正确消息协议下，2 次固定 Batch A 复跑均失败：不主动 inspect、0 多来源 Association、重复 Action、不主动 finish，均以 `no_progress` 结束。
- 相同条件下 SiliconFlow `deepseek-ai/DeepSeek-V4.1-Flash` 2/2 稳定成功。

**建议：停止优化 Rocinante 的 Dreaming 能力。Rocinante 继续负责 Ani Chat，Dreaming 默认使用 SiliconFlow `deepseek-ai/DeepSeek-V4.1-Flash`。**

---

## Phase 1：模型配置检查

| 检查项 | 结果 |
|---|---|
| `ollama show --modelfile my-rocinante` | `TEMPLATE {{ .Prompt }}` |
| `/api/show` `template_source` | **`gguf_chat_template`** |
| `/api/show` `template` | GGUF 内置 Tekken/Mistral `[INST]` 模板 |
| GGUF 元数据 `tokenizer.chat_template` | 与 `/api/show` 返回的模板一致 |
| Chat Adapter | `ollama` Python `Client.chat` → `POST /api/chat` |
| 模型能力 | `tools`, `completion` |

关键结论：

- `TEMPLATE {{ .Prompt }}` 只是 `ollama show --modelfile` 对 GGUF 内置模板的渲染产物；实际运行使用的是 GGUF 自带的 `tokenizer.chat_template`，不是这一行。
- 实际消息渲染确认：

```text
Turn 1:
<s>[INST]SYSTEM\n\nSEED[/INST]

Turn 2 (system, user, assistant, user):
<s>[INST]SEED[/INST]{"action":"search_nodes",...}</s>
[INST]SYSTEM\n\n{"type":"action_result",...}[/INST]
```

- System / User / Assistant / ActionResult 角色都被模板正确编码；user/assistant 交替校验通过。
- 该模板的一个特性：多轮时 `system` 会被拼到最后一条 `user`（即 ActionResult）之前。这是 GGUF 自带模板行为，不是本项目配置错误。
- 模板也支持 `[TOOL_CALLS]` / `[TOOL_RESULTS]`，但要求 `tool_call_id` / `tool_call.id` 为 9 位字母数字。

**未执行 Phase 2（`my-rocinante-dream-test`）**：Template 已确认正确，按任务条件无需创建独立测试模型。`my-rocinante` 原配置未修改。

---

## Phase 3：ActionResult 消息协议

### A. 当前协议：ActionResult 作为 `user` 消息

- 消息序列：`system → user(seed) → assistant(Action JSON) → user(ActionResult JSON) → ...`
- 模板渲染与交替校验均正常。
- 模型每轮都能输出 JSON Action（Run1 5/5、Run2 4/4 均被解析为合法 Action 结构），因此 **A 协议在 API/模板层面是可用的**。
- 失败发生在语义执行层：模型不遵循 Action 语义与停止条件，而非消息编码错误。

### B. Tool Message 协议对照

- 先探测原生工具调用：传入 `tools` schema 后，模型仍返回普通 JSON `content`，`message.tool_calls` 为空（0/1）。
- Ollama Python 客户端会把 `tool_calls.id` 和 `tool_call_id` 过滤掉（`ollama._types.Message` 无对应字段），直接用它无法通过模板的 9 位 ID 校验；改用原始 `/api/chat` JSON 后协议可正常渲染。
- 由于模型不会主动生成原生 `tool_calls`，B 实验将模型实际输出的 JSON Action 编码为对应 assistant `tool_calls`，再以 `role=tool` + 匹配 `tool_call_id` 回传 ActionResult；Prompt、Seed、预算、Action Schema 保持不变。
- 结果（`tmp/dream_protocol_b_run1.json`）：
  - step 1 `search_nodes` 成功；
  - step 2 模型不再输出 JSON，而是输出一段自然语言总结（`invalid`）；
  - step 3 模型回复道歉式文本（`invalid`），触发重复 Action 错误；
  - `stop_reason=no_progress`，created=0，multi-source=0，active_finish=false。

**B 协议没有解决问题，在当前 Dream Prompt 下反而破坏了 JSON Action 输出契约。**

---

## Phase 4：固定 Batch A 重跑

### 实验条件

- 数据库：`tmp/dream_A_clean.sqlite3`（已有 tmp 快照清理后重建：25 条 fact，0 条 association，0 条 edge；全程未读写 `data/`）
- Seed（4 条 408 考试 / 物理转计算机背景相关 Fact）：
  - `41f1ba7c355046be8c9a3433cb9d7f45`
  - `7e5470665ceb4ecb8ca2fb1646b0255a`
  - `87f301f1f8b046e08e56b070c6e9126e`
  - `8b334e3615b44877942b4a8d4cd5a59d`
- Dream Prompt：`persona/ani-core.md` + `persona/dream-mode.md`，未修改
- Action Schema：未修改
- 预算：`max_steps=10`, `max_model_calls=12`
- Sampling：`temperature=0.2`, `num_ctx=8192`
- 运行次数：2 次新跑（Run1 / Run2），另参考历史基线 `tmp/_dream_a_rocinante.log`

### 轨迹摘要

**历史基线（`_dream_a_rocinante.log`）**

- `search_nodes`（408 考试焦虑）
- `create_association`（**单来源** `7e547066...`，内容复述 seed）
- 两次重复同一 `search_nodes`
- `stop_reason=no_progress`，无主动 finish

**Run 1（`tmp/dream_phase4_run1.json`）**

| Step | Action | Result |
|---|---|---|
| 1 | `search_nodes` "user's anxiety about exams" | success |
| 2 | `create_association` content 复述 seed，source 仅 `7e547066...` | success（单来源） |
| 3 | `search_nodes` "user's background and current situation" | success |
| 4 | 重复相同 `create_association` | error: duplicate action |
| 5 | 重复 step 3 的 `search_nodes` | error: duplicate action |
| — | `stop_reason=no_progress`，steps=5，calls=5 | 未 finish |

**Run 2（`tmp/dream_phase4_run2.json`）**

| Step | Action | Result |
|---|---|---|
| 1 | `search_nodes` "exam preparation anxiety" | success |
| 2 | `inspect_node` `87f301f1...`（**seed 节点本身**） | success |
| 3 | 重复 step 1 的 `search_nodes` | error: duplicate action |
| 4 | 重复 step 2 的 `inspect_node` | error: duplicate action |
| — | `stop_reason=no_progress`，steps=4，calls=4 | 未 finish |

### 七项重点观察

| 观察项 | 结果 |
|---|---|
| 能否理解 Seed 已是已知证据 | **否**：两条 run 都再次搜索 seed 主题；Run2 还 inspect 了 seed 节点本身 |
| 能否主动 inspect | **否**：Run1 0 次；Run2 2 次但均为 seed，unseen inspect = 0 |
| 能否使用多个来源创建 Association | **否**：0/2；Run1 仅创建 1 个单来源 Association，内容与 seed 重复 |
| 能否根据 ActionResult 改变行动 | **否**：忽略搜索结果；收到 duplicate error 后再次执行已试过的动作，触发第二次 error |
| 是否重复搜索 | **是**：Run1、Run2 均出现相同 query 重复搜索 |
| 是否主动 finish | **否**：0/2，均以 `no_progress` 硬停止 |
| 是否出现 UUID 幻觉 | **否**：invalid UUID 0，malformed 0；但只引用了 seed 内已有 ID，未扩展到多来源 |

---

## 对比报告

> 说明：Phase 1 已确认 Template 本来就是正确的，因此“修正 Template 后”没有额外模板变更；该列即本轮正确模板下的 2 次复跑结果。

| 指标 | 原始 Rocinante（历史基线） | 修正 Template 后（本轮 2 次） |
|---|---|---|
| Inspect | 0 | 0 次有效 unseen inspect（Run2 有 2 次 inspect，但都是 seed） |
| 多来源 Association | 0（仅有 1 个单来源 Association） | 0（Run1 有 1 个单来源，Run2 为 0） |
| 重复 Action | 有（重复 search） | 2/2 次均有（每次 2 个 duplicate） |
| Action Error 恢复 | 否（重复同一 search） | 否（0/2；error 后仍执行已试过的动作） |
| UUID 正确性 | 正确（0 幻觉） | 正确（0 幻觉；仅使用 seed ID） |
| 主动 Finish | 否（`no_progress`） | 0/2（均为 `no_progress`） |
| 成功运行次数 | 0/1 | 0/2 |

### SiliconFlow 对照（同 Batch A / 同 Prompt / 同预算）

| 指标 | SiliconFlow `deepseek-ai/DeepSeek-V4.1-Flash`（2 次） |
|---|---|
| Inspect | 每次 1 个 unseen node |
| 多来源 Association | Run1: 2/2 个多来源；Run2: 3/3 个多来源 |
| 重复 Action | 0 |
| Action Error 恢复 | 无需恢复（0 error） |
| UUID 正确性 | 0 invalid / 0 malformed |
| 主动 Finish | 2/2 |
| 成功运行次数 | **2/2**（clean success） |

日志：`tmp/dream_siliconflow_run1.json`、`tmp/dream_siliconflow_run2.json`

---

## Phase 5：模型选择与止损

按任务止损条件，Rocinante 的 Dreaming 实验失败：

- 正确 Template 下仍反复搜索；
- 收到明确 Action Error 后重复已试动作；
- 无法稳定创建多来源 Association；
- 多次运行无法主动 finish；
- 需要额外硬编码限制才能推动循环，而这已由 `no_progress` 和 duplicate action 检查兜底，仍无法产生有效结果。

**最终建议：切换到 Reasoning Model 承担 Dreaming。**

- Dreaming：SiliconFlow `deepseek-ai/DeepSeek-V4.1-Flash`
- Ani Chat：继续使用 `my-rocinante`
- 共享内容不变：Ani Core Principles、Dream Mode Instructions、Memory Graph、Node/Edge Schema、Action Executor
- 架构保持模型可注入：`Dreamer(model=...)`；无需第二套 Memory 或人格

### 默认路由验证（提交前确认）

- `build_dream_model()` 返回的包装器名为 `ChatDreamModel`（原名 `OllamaDreamModel`，已重命名），它只是一个注入 `chat_fn` 的通用 Action 适配器，并不暗示走 Ollama。
- 默认构造实测：
  - `chat_fn` = `OpenAICompatChat`
  - `base_url` = `https://api.siliconflow.cn/v1`
  - `model` = `deepseek-ai/DeepSeek-V4.1-Flash`
- 通过默认构造发起一次真实请求，返回合法 `finish` JSON；请求前后 Ollama `/api/chat` POST 日志计数保持 `258 -> 258`，确认请求没有发往本地 Ollama。
- 无静默 fallback：`ChatDreamModel.decide` 直接调用注入的 `self._chat`；`OpenAICompatChat` 在 HTTP 错误时抛出异常，异常由 `Dreamer` 记录为 error/no_progress，不会回退到本地模型。

### 已落地的配置调整

- `nacremancer/config.py` 新增：
  - `DREAM_BACKEND = "siliconflow"`
  - `DREAM_LLM = "deepseek-ai/DeepSeek-V4.1-Flash"`
  - `LLM = "my-rocinante"` 保持不变（Ani Chat）
- `scripts/ops/dream_init.py` 的 `build_dream_model` / `run_dream_init` / CLI `--backend` 默认值改用 `DREAM_BACKEND`；显式 `--backend ollama` 仍可用于实验。

---

## 产物

- 排查脚本：`tmp/run_dream_phase4.py`、`tmp/run_dream_protocol_b.py`、`tmp/run_dream_siliconflow.py`、`tmp/probe_tools.py`
- 原始记录：
  - `tmp/dream_phase4_run1.json`、`tmp/dream_phase4_run2.json`、`tmp/dream_phase4_summary.json`
  - `tmp/dream_protocol_b_run1.json`
  - `tmp/dream_siliconflow_run1.json`、`tmp/dream_siliconflow_run2.json`
- 干净 Batch A 快照：`tmp/dream_A_clean.sqlite3`
- 历史基线：`tmp/_dream_a_rocinante.log`
