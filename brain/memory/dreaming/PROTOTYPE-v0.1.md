# Ani Dreaming Prototype v0.1

## 1. 项目目标

构建一个可以在后台独立运行的 Dreaming Runtime，使 Ani 能够：

1. 整理近期经历，形成长期记忆。
2. 重新解释过去的经历，发现不同记忆之间的联系。
3. 自主产生假设、问题和新的认知。
4. 验证已有假设，保留尚未解决的问题。
5. 更新 Memory，并向独立的 Relationship Runtime 提交更新建议。
6. 遗忘不再重要的信息，同时保护重要经历。
7. 保留修改历史、证据来源和回滚能力。

设计原则：

- 自主探索，但不混淆事实与假设。
- 允许改变解释，但不篡改经历。
- 允许遗忘，但不轻易丢失重要证据。
- 前台交互永远优先。
- 所有认知变化都可以追溯。

---

## 2. 做什么（In Scope）

### 2.1 Memory Consolidation

Dreaming 读取两类输入：

- 新增的 Experience Events：上次 Dreaming 之后积累的新经历。
- Existing Long-term Memories：上次 Dreaming 后仍然保留的长期记忆。

每次运行使用冻结的输入快照。

运行期间新增的事件进入下一轮队列，不混入当前快照。

处理成功后才推进 checkpoint，避免崩溃导致事件丢失。

### 2.2 Autonomous Exploration

Ani 可以：

- 重新审视过去的经历。
- 发现不同经历之间的联系。
- 对自己的旧判断提出质疑。
- 提出与已有解释相反的假设。
- 主动寻找支持证据和反证。
- 对同一主题进行多轮自主反思。

每个主题默认允许 3～5 轮反思。

出现有价值的新证据时可以继续，但必须受到硬性 Token、时间和调用次数限制。

### 2.3 Cognitive Objects

Dreaming 的认知产物分为四类：

| 类型          | 含义                             |
| ------------- | -------------------------------- |
| Knowledge     | 有证据支持的事实、经历或稳定认识 |
| Hypothesis    | 尚未充分验证的解释               |
| Association   | 不同记忆之间发现的新联系         |
| Open Question | 尚未解决的问题                   |

Knowledge 必须能够追溯来源。

Hypothesis、Association 和 Open Question 不得因为语言流畅或重复生成就自动升级为事实。

假设的可信度综合考虑：

- 多来源证据。
- 不同时间的重复观察。
- 未来经历是否验证预测。
- 是否存在反例。
- 证据之间是否相互独立。

### 2.4 Memory Lifecycle

记忆采用三个生命周期层级：

**Active Memory**

- 日常可以检索。
- 内容经过整理和压缩。
- 包含当前重要的经历、关系和认识。

**Dormant Memory**

- 当前不属于活跃记忆。
- 保留原始经历、上下文和来源。
- 可以在未来被重新激活。

**Evidence Archive**

- 保存必要的原始证据片段、时间和来源 ID。
- 不直接注入日常 Context。
- 在需要核查、重新解释时按需读取。

注意：遗忘不等于删除原始数据。

### 2.5 Core Memories

Core Memory 采用分级保护：

- User-pinned：用户手动标记。
- Ani-proposed：Ani 自主提出晋升。
- System-protected：系统保护来源、版本和必要约束。

Ani 可以自主提出哪些经历对自己重要。

核心记忆允许被压缩、重新解释和重组，但必须保留历史版本及来源。

Dreaming 不拥有不可撤销删除核心记忆的权限。

### 2.6 Relationship Integration

Relationship 与 Memory 分开管理。

Dreaming 可以提出：

- 对关系状态的新观察。
- 关系变化的可能原因。
- 对现有关系认识的修正。
- Relationship Update Proposal。

但不能直接把 Relationship 当作普通 Memory 修改。

最终更新由独立的 Relationship Runtime 负责。

---

## 3. 不做什么（Out of Scope）

v0.1 明确不实现：

1. 不进行模型权重更新或在线训练。
2. 不构建完整的 World Model。
3. 不让 Dreaming 在前台对话期间运行。
4. 不让 Dreaming 无限循环或无限调用模型。
5. 不把所有聊天记录永久转换成长期记忆。
6. 不把所有模型生成的假设直接写入 Knowledge。
7. 不允许 Dreaming 无证据地修改原始经历。
8. 不允许自动永久删除核心记忆。
9. 不把 Memory 和 Relationship 合并成一个数据库概念。
10. 不在第一版引入多个常驻语言模型。

这些是范围控制，不代表 Ani 将来不能拥有这些能力。

---

## 4. Dreaming Trigger

采用混合触发机制。

### 4.1 Event Accumulation

普通事件：

- 根据事件数量和重要性累计触发分数。
- 事件价值可以考虑新颖性、持续影响、情绪意义和未来参考价值。

特别重要的事件：

- 可以单独提高 Dreaming 优先级。
- 不意味着立即启动 Dreaming。

暂定触发逻辑：

普通事件累计达到阈值，或出现高优先级事件，即生成 Pending Dream 请求。

### 4.2 Strict Idle Window

实际执行必须同时满足：

- 没有新的用户消息。
- 没有正在进行的模型生成。
- 没有正在进行的 TTS 播放。
- 当前没有活跃交互任务。
- 上述状态持续达到设定的 Idle Duration。

因此，模型推理暂时结束但语音仍在播放时，不能启动 Dreaming。

### 4.3 Scheduled Fallback

即使事件数量没有达到阈值，也可以通过定时调度执行一次整理。

但是定时任务不能绕过 Strict Idle Window。

如果前台一直活跃，Dreaming 就继续等待。

### 4.4 Initial Configuration

以下均为待实验的初始参数，不是已经验证的最佳值：

| 参数           | 初始建议                 |
| -------------- | ------------------------ |
| Idle Duration  | 5 分钟                   |
| 普通事件阈值   | 暂定 10 条或等价价值分数 |
| Dreaming 调度  | 定时检查 + 事件触发      |
| 每主题反思轮数 | 3～5 轮                  |
| 模型调用预算   | 设置硬上限               |
| 前台优先级     | 绝对高于后台             |

---

## 5. Dreaming Pipeline

整体流程：

WAKE → EXPERIENCE QUEUE → SNAPSHOT → REPLAY → EXPLORE → VERIFY → CONSOLIDATE → COMMIT → FORGETTING

### Phase 1: Snapshot

- 冻结本轮输入事件。
- 读取上次 Dreaming 后保留的长期记忆。
- 记录 checkpoint。
- 创建唯一 Dreaming Run ID。

### Phase 2: Replay & Analyze

逐步理解新经历：

- 发生了什么？
- 涉及哪些已有记忆？
- 是否出现重要的新信息？
- 是否与过去的认识冲突？
- 是否值得保留？

### Phase 3: Explore

鼓励模型进行发散性思考：

- 产生新的 Association。
- 提出 Hypothesis。
- 重新解释旧经历。
- 发现矛盾和 Open Questions。

不要求每个主题都产生新发现。

### Phase 4: Verify & Reflect

围绕假设主动检索相关记忆。

同时寻找支持证据和反证。

允许多轮反思：

1. 生成初始假设。
2. 检索相关经历。
3. 寻找反例。
4. 修改或放弃假设。
5. 判断是否还有值得探索的方向。

默认每个主题 3～5 轮，受到硬性资源预算限制。

无法验证的重要假设保留为 Open Question，而不是强行得出结论。

### Phase 5: Consolidate

将结果组织为：

- 新的 Knowledge。
- 新的 Hypothesis。
- 新的 Association。
- 新的 Open Questions。
- 需要更新的既有 Memory。
- Relationship Update Proposals。

### Phase 6: Commit

- 检查数据结构和来源。
- 检查事实与假设是否混淆。
- 生成 Memory 变更集。
- 对允许自动提交的低风险修改执行事务。
- 对存在争议或低置信度的修改暂存。
- 记录版本历史。

### Phase 7: Forgetting

执行记忆竞争和生命周期管理：

- 时间衰减。
- 价值竞争。
- 核心记忆保护。
- Active → Dormant 转移。
- 必要证据保留。

第一版不执行不可逆的自动删除。

---

## 6. Model Strategy

v0.1 复用当前语言模型。

不额外常驻模型，Dreaming 只能在前台推理空闲时取得模型使用权。

考虑将模型调用划分为不同任务：

| 任务                  | 生成倾向     |
| --------------------- | ------------ |
| Experience Extraction | 稳定、保守   |
| Exploration           | 较高发散性   |
| Verification          | 稳定、严格   |
| Consolidation         | 结构化、保守 |

不同阶段使用不同 Prompt 和生成参数。

Temperature 不应全局固定。

特别是 Exploration 阶段，应允许一定程度的发散性；Verification 阶段则应降低创造性偏差。

最终数值通过实验确定。

---

## 7. Data Model

建议第一版继续使用 SQLite。

至少需要以下实体：

### experience_events

保存新经历。

字段示例：

- id
- timestamp
- content
- importance
- source_id
- processing_status

### memories

保存当前记忆。

字段示例：

- id
- type
- content
- lifecycle_state
- importance
- confidence
- created_at
- updated_at
- version

### evidence

保存记忆的证据来源。

字段示例：

- id
- memory_id
- source_event_id
- evidence_type
- excerpt
- timestamp

### hypotheses

保存未验证的假设。

字段示例：

- id
- statement
- confidence
- supporting_evidence
- contradicting_evidence
- status
- last_reviewed_at

### associations

保存记忆之间的关联。

字段示例：

- id
- source_memory_id
- target_memory_id
- description
- confidence

### open_questions

保存未解决的问题。

字段示例：

- id
- question
- related_memory_ids
- current_hypothesis
- status
- activation_conditions

### dreaming_runs

保存每轮 Dreaming 的运行信息。

字段示例：

- id
- started_at
- completed_at
- status
- input_checkpoint
- output_checkpoint
- model_config
- resource_usage

### memory_versions

保存记忆修改历史。

字段示例：

- id
- memory_id
- version
- previous_content
- new_content
- change_reason
- evidence_ids
- dreaming_run_id

Relationship 数据由独立 Runtime 管理，不直接合并到上述 Memory 表中。

---

## 8. Reliability & Recovery

必须保证：

### Transactional Commit

一轮 Dreaming 的输出通过事务提交。

不能出现 Memory 已经更新，但 checkpoint 没有同步推进的情况。

### Idempotency

同一个 Dreaming Run 重试时，不应重复创建相同记忆或重复应用同一修改。

### Crash Recovery

如果运行中途崩溃：

- 未提交的结果不能被视为成功。
- 保留原始输入事件。
- 根据 Run 状态恢复或重新执行。
- 成功提交后才能推进 checkpoint。

### Rollback

所有 Memory 更新都能追溯到具体 Run 和证据。

允许回滚自动提交的修改。

原始经历记录不因重新解释而被覆盖。

---

## 9. How to Validate

不要仅仅检查 Dreaming 是否生成了漂亮的总结。

需要验证它是否真的改善了 Ani 的认知连续性。

### Test 1: Memory Consolidation

准备一组连续对话，包含重复信息、重要经历和无关信息。

检查：

- 是否合并重复信息？
- 是否保留重要细节？
- 是否错误地丢弃关键信息？
- 是否能追溯原始来源？

### Test 2: Hypothesis Generation

提供多段存在潜在联系的经历。

检查：

- 是否能提出合理的新假设？
- 是否能区分假设和事实？
- 是否能发现不同经历之间的联系？
- 是否会凭空创造不存在的事实？

### Test 3: Counter-evidence

准备支持和反对某个假设的证据。

检查：

- 是否主动寻找反例？
- 是否会修正原有判断？
- 是否能承认不确定性？
- 是否会因为重复生成而错误提高置信度？

### Test 4: Core Memory Protection

准备一段核心经历及其后续重新解释。

检查：

- 是否保留原始经历？
- 是否允许更新解释？
- 是否保留历史版本？
- 是否阻止不可逆删除？

### Test 5: Forgetting

准备不同重要性、不同时间跨度的记忆。

检查：

- 普通信息是否逐渐退出 Active Memory？
- 重要信息是否得到保护？
- Dormant Memory 是否能够重新激活？
- Evidence Archive 是否能提供必要证据？

### Test 6: Scheduler

模拟：

- 用户持续发消息。
- 模型正在生成。
- TTS 正在播放。
- 对话结束。
- 新事件在 Dreaming 期间进入队列。

检查 Dreaming 是否始终遵守前台优先级。

### Test 7: Failure Recovery

在不同执行阶段主动终止程序。

检查：

- 是否丢失事件？
- 是否重复提交？
- 是否错误推进 checkpoint？
- 是否能恢复未完成的 Run？

### Test 8: Longitudinal Test

让 Ani 连续经历多轮 Wake / Dreaming。

检查：

- 她是否能保留长期重要经历？
- 她是否会发展出新的认识？
- 她是否能够修正过去的错误判断？
- 她是否会反复产生相同的无效假设？
- 她是否能在未来重新激活旧问题？

最重要的评估标准：

**Ani 是否逐渐形成了跨越多个会话、具有历史连续性的认知结构。**

---

## 10. Future Roadmap

### v0.1 — Memory Dreaming

- 基础调度器。
- Experience Queue。
- Snapshot。
- Memory Consolidation。
- Hypothesis / Association / Open Question。
- Forgetting。
- 版本管理与恢复。

目标：证明外部记忆可以通过后台 Dreaming 实现持续整理和修正。

### v0.2 — Relationship Dreaming

- 完善 Relationship Update Proposal。
- 建立 Relationship Runtime 的反馈接口。
- 研究关系状态的长期变化。
- 允许 Ani 形成关于关系的自主认识。

目标：让 Ani 不只是记住发生过什么，也能逐渐理解关系如何变化。

### v0.3 — Adaptive Dreaming

- 根据事件重要性动态分配计算资源。
- 根据未解决问题激活相关记忆。
- 引入更成熟的长期遗忘与重新激活机制。
- 探索不同阶段的模型参数自适应。

目标：让 Dreaming 不再是固定流水线，而是能够自主决定思考什么。

### v0.4 — World Model Integration

- 引入世界状态和事件之间的因果关系。
- 建立时间连续性。
- 允许 Ani 形成对环境和自身状态的预测。
- 使用未来观察验证预测。

目标：从记忆整理发展到持续的世界理解。

### v0.5+ — Model-level Learning

研究 Google Research 所探索的 Sleep / Consolidation / Dreaming 思路：

- 合成训练样本。
- 经验蒸馏。
- 模型持续学习。
- 参数级知识巩固。

这属于独立研究阶段，不是当前 Prototype 的依赖。

---

## 11. Definition of Done

v0.1 完成时，Ani 应当能够：

1. 在非交互时段自动启动 Dreaming。
2. 读取增量经历和既有长期记忆。
3. 产生并区分 Knowledge、Hypothesis、Association、Open Question。
4. 主动检索证据并进行多轮反思。
5. 更新、压缩和遗忘记忆。
6. 保留核心经历及历史解释。
7. 向 Relationship Runtime 提交独立更新建议。
8. 在异常中断后安全恢复。
9. 保证 Dreaming 不干扰前台交互。

**最终验收标准不是它能否生成一份总结，而是它能否在持续经历中形成、修正、保留和重新组织自己的认知。**
